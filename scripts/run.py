#!/usr/bin/env python3
"""Run a VLM under one or more sparsification settings and record what happened.

    python3 scripts/run.py --video clip.mp4 --output results.json
    python3 scripts/analyze_gain.py results.json

Appends the clip to LLaVA-OneVision one frame at a time, sparsifying only the
frame-appending forwards. That is the I/O stage the paper measures. The mask is
chosen once per frame from that frame's own activations, so every selected
weight row is read once and used by all of the frame's tokens. This harness
starts from an empty KV cache: an accuracy benchmark must supply its own prompt
prefill and decoding path.

Each axis is a separate flag, so one thing changes at a time:

    --policy topk chunk       which selection policies to run
    --sparsity 0.3 0.5 0.7    the levels to sweep
    --sparsity-profile PATH   spread each level over layers as the paper does,
                              from configs/teal-*.json. Uniform without it
    --profile PATH            a table from profile_flash.py, or a bundled name
    --orders PATH             a hot-cold order from reorder.py, for chunk only as in
                              the paper. --reorder-topk applies it to top-k as well
    --params PATH             per-shape windows from tune_chunk_params.py, or a
                              bundled name
    --offload-dir DIR         put the weights on disk and time the reads
    --offload-scope SCOPE     sparse projections, or the whole language backbone

Without --offload-dir the weights stay in memory, the selection is applied to
the activations as a mask, and read cost comes from the latency model. That
needs no kernel and no flash. With --offload-dir the weights move to disk and
the reads are timed, so point it at the drive you mean to measure. The reader
opens those files with O_DIRECT and falls back to buffered reads elsewhere,
which would time the page cache instead. The language backbone is not resident
in that mode, so every forward reads and a sweep moves a lot of data. Each
neuron order has its own dump there, in original/ and reordered/.

This writes results and prints a short summary. analyze_gain.py is what compares
them, so a slow run on a device and the reading of its numbers stay separate.
"""

import argparse
import hashlib
import os
import sys
import json
import re
from statistics import NormalDist

import numpy as np
import torch

import vlmflash
from _lock import exclusive
from _vlm import (
    append_frames,
    capturing_masks,
    encode_video,
    load_frames,
    load_model,
    contiguity_summary,
)

FORMAT = "vlmflash-run-v4"
_FIRST_LAYER_QKV = re.compile(r"(?:^|\.)layers\.0\.self_attn\.[qkv]_proj$")


def bca_interval(samples: list[float], draws: int = 10_000) -> list[float] | None:
    """95% BCa bootstrap interval for a median."""
    if len(samples) < 2:
        return None
    values = np.asarray(samples, dtype=float)
    estimate = float(np.median(values))
    rng = np.random.default_rng(0)
    boot = np.median(rng.choice(values, size=(draws, len(values)), replace=True), axis=1)
    # Avoid infinities for a sample where every bootstrap median equals estimate.
    p = np.clip(np.mean(boot < estimate), 1 / (2 * draws), 1 - 1 / (2 * draws))
    normal = NormalDist()
    z0 = normal.inv_cdf(float(p))
    jackknife = np.asarray([np.median(np.delete(values, i)) for i in range(len(values))])
    centered = jackknife.mean() - jackknife
    denom = 6 * np.sum(centered ** 2) ** 1.5
    acceleration = float(np.sum(centered ** 3) / denom) if denom else 0.0

    def adjusted(alpha: float) -> float:
        z = normal.inv_cdf(alpha)
        return normal.cdf(z0 + (z0 + z) / (1 - acceleration * (z0 + z)))

    low, high = (float(np.quantile(boot, np.clip(adjusted(a), 0, 1)))
                 for a in (0.025, 0.975))
    return [low, high]


def sweep_levels(policies, sparsity):
    """The levels to run per policy.

    Chunk keeps less importance than top-k at a given budget, so its curve
    starts below top-k's. One extra level underneath gives every top-k point
    something for analyze_gain.py to interpolate between. It may be dense.
    """
    levels = {name: list(sparsity) for name in policies}
    if "chunk" in levels and "topk" in levels and min(sparsity) > 0:
        levels["chunk"].insert(0, round(max(0.0, min(sparsity) - 0.15), 2))
    return levels


def orders_for(policy, orders, reorder_topk):
    """The neuron order a policy reads.

    The paper compares chunk selection on reordered weights with top-k on the
    weights as they come, so top-k is only reordered on request.
    """
    return orders if policy != "topk" or reorder_topk else None


class _Formatter(argparse.ArgumentDefaultsHelpFormatter,
                 argparse.RawDescriptionHelpFormatter):
    """Keep the module docstring's layout and print every default."""
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=_Formatter)
    ap.add_argument("--model", default="llava-hf/llava-onevision-qwen2-7b-ov-hf",
                    help="the 0.5b-ov variant is a 1.8 GB download and a 0.7 GB dump, "
                         "against 16 GB and 13 GB for this one. --orders needs two dumps")
    ap.add_argument("--video", default=None,
                    help="a video file. Omit for a synthetic clip, or write one with "
                         "make_clip.py")
    ap.add_argument("--frames", type=int, default=32,
                    help="frames sampled over the clip. 32 is the lmms-eval default")
    ap.add_argument("--frames-per-chunk", type=int, default=1,
                    help="frames appended per forward. One mask is chosen per chunk, "
                         "and the paper appends one frame at a time")
    ap.add_argument("--policy", nargs="+", default=["topk", "chunk"],
                    choices=["topk", "chunk"],
                    help="running both is what lets analyze_gain.py compare them")
    ap.add_argument("--sparsity", type=float, nargs="+", default=[0.3, 0.4, 0.5, 0.6, 0.7],
                    help="the paper sweeps 0 to 0.7 in steps of 0.1")
    ap.add_argument("--sparsity-profile", default=None,
                    help="layer-wise sparsity, e.g. configs/teal-llava-onevision-7b.json")
    ap.add_argument("--profile", default="orin-agx",
                    help="latency table, a bundled name or a path from profile_flash.py")
    ap.add_argument("--orders", default=None,
                    help="hot-cold order from reorder.py, applied to chunk only")
    ap.add_argument("--reorder-topk", action="store_true",
                    help="apply --orders to top-k too. The paper's baseline is not reordered")
    ap.add_argument("--params", default=None,
                    help="per-shape chunk windows, a bundled name or a path from "
                         "tune_chunk_params.py. Follows --profile when that is a bundled name")
    ap.add_argument("--offload-dir", default=None,
                    help="put the weights here and time the reads. Must be on the "
                         "drive you are measuring")
    ap.add_argument("--offload-scope", choices=["full-backbone", "projections"],
                    default="full-backbone", help="with --offload-dir, stream the "
                    "whole language backbone or sparse projections only")
    ap.add_argument("--offload-threads", type=int, default=8,
                    help="reader threads for full-backbone flash offload")
    ap.add_argument("--max-read-kb", type=int, default=768,
                    help="largest physical read request for full-backbone offload")
    ap.add_argument("--repeats", type=int, default=30,
                    help="independent frame-append measurements per configuration")
    ap.add_argument("--output", required=True,
                    help="where to write the results, e.g. out/results.json")
    args = ap.parse_args()

    if args.repeats < 1:
        raise SystemExit("--repeats must be at least 1")
    if args.reorder_topk and not args.orders:
        raise SystemExit("--reorder-topk needs --orders")
    if args.orders and not args.reorder_topk and "chunk" not in args.policy:
        raise SystemExit("--orders applies to chunk only; add --reorder-topk to reorder top-k")

    for flag, path in (("--sparsity-profile", args.sparsity_profile), ("--orders", args.orders)):
        if path and not os.path.exists(path):
            raise SystemExit(f"{flag} {path} does not exist")
    if args.params is None and args.profile in vlmflash.bundled_profiles():
        args.params = args.profile
    # Resolve every input before the model loads, so a typo fails at once.
    table = vlmflash.LatencyTable.load(args.profile)
    try:
        params = (vlmflash.load_chunk_params(args.params) if args.params
                  else vlmflash.ChunkParams())
        plan = {name: [(level, vlmflash.layerwise_sparsity(args.sparsity_profile, level)
                        if args.sparsity_profile else level) for level in levels]
                for name, levels in sweep_levels(args.policy, args.sparsity).items()}
    except ValueError as error:
        raise SystemExit(str(error)) from None
    orders = vlmflash.load_orders(args.orders) if args.orders else None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = load_model(args.model, device)
    frames, synthetic = load_frames(args.video, args.frames)
    video_tokens = encode_video(model, processor, frames, device)
    per_frame = video_tokens.shape[0] // len(frames)
    chunk_tokens = per_frame * args.frames_per_chunk
    forwards = -(-video_tokens.shape[0] // chunk_tokens)

    print(f"{args.model} on {device}, {len(frames)} frames"
          f"{' (synthetic)' if synthetic else f' from {args.video}'}")
    print(f"{video_tokens.shape[0]} video tokens, {per_frame} per frame, "
          f"{forwards} forwards of {chunk_tokens}")
    print(f"latency table {table.meta.get('device', args.profile)}, reads "
          f"{'measured' if args.offload_dir else 'estimated'}"
          f" ({args.offload_scope if args.offload_dir else 'sparse projections'})"
          f"{'' if not orders else ', reordered' if args.reorder_topk else ', chunk reordered'}")

    make = {"topk": lambda: vlmflash.TopKPolicy(table),
            "chunk": lambda: vlmflash.ChunkPolicy(table, params)}
    configs = []
    for name in args.policy:
        order = orders_for(name, orders, args.reorder_topk)
        for sparsity, spread in plan[name]:
            handle = vlmflash.attach(model, policy=make[name](),
                                     include=vlmflash.DEFAULT_INCLUDE,
                                     sparsity=spread, orders=order)
            if args.offload_dir:
                # Reused across configurations after the first in each order.
                vlmflash.offload(handle, os.path.join(args.offload_dir,
                                                      "reordered" if order else "original"),
                                 num_threads=args.offload_threads,
                                 max_read_kb=args.max_read_kb,
                                 full_backbone=args.offload_scope == "full-backbone")
            samples = []
            records, masks = [], []
            for repeat in range(args.repeats):
                # A new DynamicCache is created by append_frames for each
                # repeat. Keep the flash dump but do not carry its I/O counter.
                handle.extra_io_us = 0.0
                nonprojection_io = [0.0]
                with capturing_masks(model, handle) as repeat_masks:
                    _, repeat_records, io_us = append_frames(
                        model, video_tokens, chunk_tokens, device,
                        sparsify=True,
                        after_chunks=lambda: nonprojection_io.__setitem__(0, handle.extra_io_us))
                if repeat == 0:
                    dense = {n for n in handle.names if model.get_submodule(n).nc_sparsity == 0}
                    records = repeat_records
                    masks = repeat_masks + [torch.ones(r.num_rows, dtype=torch.bool)
                                            for r in records if r.module in dense]
                sparse_ms = io_us / 1000 / forwards if args.offload_dir else None
                common_ms = (nonprojection_io[0] / 1000 / forwards
                             if args.offload_dir else None)
                samples.append({"sparse": sparse_ms, "common_backbone": common_ms,
                                "total": (sparse_ms + common_ms if args.offload_dir else None)})
            handle.detach()
            if not records:
                raise SystemExit(f"nothing was sparsified at sparsity {sparsity}")
            contiguity, runs, histogram = contiguity_summary(masks)
            est = sum(r.est_cost_ms for r in records if r.est_cost_ms)
            first_layer_qkv = [r for r in records if _FIRST_LAYER_QKV.search(r.module)]
            if not first_layer_qkv:
                raise SystemExit("could not identify layer-0 q/k/v projections")
            sparse_measured_ms = (float(np.median([s["sparse"] for s in samples]))
                                  if args.offload_dir else None)
            common_measured_ms = (float(np.median([s["common_backbone"] for s in samples]))
                                  if args.offload_dir else None)
            total_measured_ms = (float(np.median([s["total"] for s in samples]))
                                 if args.offload_dir else None)
            estimated_sparse_ms = est / forwards
            configs.append({
                "policy": name,
                "sparsity": sparsity,
                "reordered": order is not None,
                "rows": sum(r.num_selected for r in records) / sum(r.num_rows for r in records),
                "importance": sum(r.sum_values for r in records) / sum(r.total_values for r in records),
                # Layer-0 q/k/v share the same pre-attention input for both policies.
                "first_layer_qkv_importance": (
                    sum(r.sum_values for r in first_layer_qkv)
                    / sum(r.total_values for r in first_layer_qkv)
                ),
                "contiguity": contiguity,
                "runs": runs,
                "contiguity_histogram": {str(k): v for k, v in sorted(histogram.items())},
                # Retain the v3 comparison field alongside the latency breakdown.
                "read_ms": total_measured_ms if args.offload_dir else estimated_sparse_ms,
                "latency_ms": {
                    "estimated_sparse": estimated_sparse_ms,
                    "measured_sparse": sparse_measured_ms,
                    "measured_common_backbone": common_measured_ms,
                    "measured_total": total_measured_ms,
                },
                "latency_samples_ms": samples,
                "latency_bca95_ms": ({
                    "sparse": bca_interval([s["sparse"] for s in samples]),
                    "common_backbone": bca_interval([s["common_backbone"] for s in samples]),
                    "total": bca_interval([s["total"] for s in samples]),
                } if args.offload_dir else None),
            })
            print(f"  {name:5s} {sparsity:.2f}  rows {100 * configs[-1]['rows']:.1f}%  "
                  f"import {100 * configs[-1]['importance']:.1f}%  "
                  f"read {configs[-1]['read_ms']:.2f} ms/forward (median of {args.repeats})")

    doc = {
        "format": FORMAT,
        "model": args.model,
        "device": device,
        "frames": len(frames),
        "tokens_per_frame": per_frame,
        "forwards": forwards,
        "repeats": args.repeats,
        "workload": {
            "stage": "frame-appending",
            "initial_kv_cache": "empty",
            "frame_logits": "not computed",
            "accuracy_evaluation": "not included",
        },
        "measurement": {
            "summary": "median latency per frame-appending forward",
            "confidence_interval": "95% BCa bootstrap, 10000 resamples",
        },
        "profile": args.profile,
        "profile_device": table.meta.get("device"),
        "profile_metadata": table.meta,
        "profile_sha256": hashlib.sha256(
            json.dumps(table.as_dict(), sort_keys=True).encode()
        ).hexdigest(),
        "orders": args.orders,
        "params": args.params,
        "sparsity_profile": args.sparsity_profile,
        "reads": "measured" if args.offload_dir else "estimated",
        "offload": {
            "enabled": bool(args.offload_dir),
            "scope": ({"full-backbone": "full-language-model-backbone",
                       "projections": "sparse-projections-only"}[args.offload_scope]
                      if args.offload_dir else None),
            "directory": os.path.abspath(args.offload_dir) if args.offload_dir else None,
            "reader_threads": args.offload_threads if args.offload_dir else None,
            "max_read_kb": args.max_read_kb if args.offload_dir else None,
        },
        "contiguity_unit": "selected-weight rows per maximal run",
        "synthetic_clip": synthetic,
        "configs": configs,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(doc, f, indent=1)
    print(f"\nwrote {len(configs)} configurations to {args.output}")
    print(f"python3 scripts/analyze_gain.py {args.output}")
    if synthetic:
        print("this was a synthetic clip. Write one with make_clip.py, or pass "
              "--video, before\nreading anything into the numbers")


if __name__ == "__main__":
    if "--offload-dir" in sys.argv:
        # Timing real reads, so hold the drive the way the other scripts do.
        with exclusive(" ".join(sys.argv)):
            main()
    else:
        main()
