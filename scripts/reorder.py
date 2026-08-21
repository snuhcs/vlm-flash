#!/usr/bin/env python3
"""Hot-cold reordering: work out a neuron order and write it out (paper Sec. 3.3).

    python3 scripts/reorder.py --video clip.mp4 --output orders.npz
    python3 scripts/run.py --video clip.mp4 --orders orders.npz

Neurons that are selected often are not adjacent in the checkpoint, so even a
good runtime selection ends up scattered across the file. This counts how often
each neuron is selected over a short calibration run, sorts each projection's
inputs hottest first, and writes that permutation out. Runtime chunk selection
then has something to find.

The counting runs on the plain model, before any attach(). The paper counts a
neuron active when it is in the top half by importance, whatever sparsity the
model later runs at, which is why --sparsity here is fixed at 0.5 and is not
the sparsity you will run with.

Calibration wants real activation statistics, so calibrate on real clips.
scripts/make_clip.py writes a synthetic one that is at least not
degenerate.
"""

import argparse
import os

import numpy as np
import torch

import vlmflash
from _vlm import append_frames, encode_video, load_frames, load_model


class _Formatter(argparse.ArgumentDefaultsHelpFormatter,
                 argparse.RawDescriptionHelpFormatter):
    """Keep the module docstring's layout and print every default."""
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=_Formatter)
    ap.add_argument("--model", default="llava-hf/llava-onevision-qwen2-7b-ov-hf")
    ap.add_argument("--video", default=None, help="a clip to calibrate on")
    ap.add_argument("--frames", type=int, default=32,
                    help="frames sampled over the clip. 32 is the lmms-eval default")
    ap.add_argument("--frames-per-chunk", type=int, default=1)
    ap.add_argument("--output", required=True,
                    help="where to write the permutation, e.g. out/orders.npz")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, processor = load_model(args.model, device)
    frames, synthetic = load_frames(args.video, args.frames)
    video_tokens = encode_video(model, processor, frames, device)
    per_frame = video_tokens.shape[0] // len(frames)
    chunk_tokens = per_frame * args.frames_per_chunk
    print(f"{args.model} on {device}, {len(frames)} frames"
          f"{' (synthetic)' if synthetic else f' from {args.video}'}, "
          f"{chunk_tokens} tokens per chunk")

    with vlmflash.FrequencyProfiler(
        model, include=vlmflash.DEFAULT_INCLUDE, sparsity=0.5
    ) as profiler:
        append_frames(model, video_tokens, chunk_tokens, device)
    orders = profiler.orders()
    print(f"profiled {len(orders)} projections over {profiler.num_samples} forwards")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    np.savez_compressed(args.output, **{k: v.cpu().numpy() for k, v in orders.items()})
    print(f"wrote {args.output}")
    if synthetic:
        print("this order came from a synthetic clip, so calibrate on a real one "
              "before you trust it")


if __name__ == "__main__":
    main()
