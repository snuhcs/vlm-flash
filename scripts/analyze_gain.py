#!/usr/bin/env python3
"""Read what run.py recorded and compare the policies.

    python3 scripts/analyze_gain.py results.json

Prints one row per configuration, then reads the chunk curve at each top-k
point on a retained-importance axis. Comparing the two policies at the same
sparsity is not a fair trade, because a chunked mask keeps less importance than
top-k for the same number of rows. ``importance`` aggregates every attached
projection; ``first_layer_qkv_importance`` is a local sensitivity proxy measured
before either policy can affect a later activation. The second is skipped for a
run with a layer-wise sparsity profile. Neither substitutes for accuracy.

When repeated measured samples are present, matched speedups receive a 95% BCa
bootstrap interval from the recorded samples. The latency model is never
re-evaluated here.

"""

import argparse
import json
from statistics import NormalDist

import numpy as np


def bca_gain_interval(top, lower, upper, lower_importance, upper_importance, target,
                      draws=10_000):
    """BCa interval for top-k / interpolated-chunk median latency."""
    if min(len(top), len(lower), len(upper)) < 2:
        return None

    def estimate(a, b, c):
        return float(np.median(a) / np.interp(target, [lower_importance, upper_importance],
                                               [np.median(b), np.median(c)]))

    # The interpolation axis is deterministic retained importance; its two
    # latency samples are independent repeated measurements.
    point = estimate(np.asarray(top), np.asarray(lower), np.asarray(upper))
    rng = np.random.default_rng(0)
    boot = np.empty(draws)
    for i in range(draws):
        boot[i] = estimate(rng.choice(top, len(top), replace=True),
                           rng.choice(lower, len(lower), replace=True),
                           rng.choice(upper, len(upper), replace=True))
    normal = NormalDist()
    p = np.clip(np.mean(boot < point), 1 / (2 * draws), 1 - 1 / (2 * draws))
    z0 = normal.inv_cdf(float(p))
    jackknife = []
    for values, others in ((top, (lower, upper)), (lower, (top, upper)),
                           (upper, (top, lower))):
        for i in range(len(values)):
            changed = np.delete(values, i)
            if values is top:
                jackknife.append(estimate(changed, *others))
            elif values is lower:
                jackknife.append(estimate(others[0], changed, others[1]))
            else:
                jackknife.append(estimate(others[0], others[1], changed))
    centered = np.mean(jackknife) - np.asarray(jackknife)
    denom = 6 * np.sum(centered ** 2) ** 1.5
    acceleration = float(np.sum(centered ** 3) / denom) if denom else 0.0
    def adjusted(alpha):
        z = normal.inv_cdf(alpha)
        return normal.cdf(z0 + (z0 + z) / (1 - acceleration * (z0 + z)))
    return [float(np.quantile(boot, np.clip(adjusted(a), 0, 1)))
            for a in (0.025, 0.975)]


def load(path: str) -> dict:
    with open(path) as f:
        doc = json.load(f)
    if doc.get("format") not in {"vlmflash-run-v3", "vlmflash-run-v4"}:
        raise SystemExit(f"{path}: not a run.py result file")
    return doc


def order_note(doc: dict) -> str:
    """Which policies read reordered weights. Older files reordered every one."""
    if not doc["orders"]:
        return ""
    names = sorted({c["policy"] for c in doc["configs"] if c.get("reordered", True)})
    everything = len(names) == len({c["policy"] for c in doc["configs"]})
    return ", reordered" if everything else f", {' and '.join(names)} reordered"


def latency(c: dict, key: str = "reported") -> float:
    """Read a v4 latency component, retaining v3 result compatibility."""
    parts = c.get("latency_ms")
    if not parts or key == "reported":
        return c["read_ms"]
    value = parts.get(key)
    if value is None:
        raise SystemExit(f"this result has no {key} latency (run it with --offload-dir)")
    return value


def table(doc: dict) -> None:
    print(f"{'policy':7s} {'sparsity':>9s} {'rows%':>7s} {'import%':>8s} "
          f"{'contig':>7s} {'read ms':>8s}")
    for c in doc["configs"]:
        print(f"{c['policy']:7s} {c['sparsity']:9.2f} {100 * c['rows']:7.1f} "
              f"{100 * c['importance']:8.1f} {c['contiguity']:7.1f} "
              f"{latency(c):8.2f}")
        parts = c.get("latency_ms")
        if parts and parts["measured_total"] is not None:
            print(f"{'':7s} {'':9s}  sparse: estimated {parts['estimated_sparse']:.2f} ms, "
                  f"measured {parts['measured_sparse']:.2f} ms; "
                  f"common backbone: {parts['measured_common_backbone']:.2f} ms")
        ci = c.get("latency_bca95_ms")
        if ci and ci.get("total"):
            print(f"{'':7s} {'':9s}  total 95% BCa CI: "
                  f"[{ci['total'][0]:.2f}, {ci['total'][1]:.2f}] ms")


def matched(doc: dict, metric: str) -> list[dict]:
    """Read the chunk curve at each top-k point on one quality-proxy axis."""
    configs = doc["configs"]
    try:
        topk = sorted([c for c in configs if c["policy"] == "topk"], key=lambda c: c[metric])
        chunk = sorted([c for c in configs if c["policy"] == "chunk"], key=lambda c: c[metric])
    except KeyError:
        raise SystemExit(f"this result has no {metric}; rerun scripts/run.py") from None
    if not topk or len(chunk) < 2:
        return []
    imp = [c[metric] for c in chunk]
    cost = [latency(c) for c in chunk]
    out = []
    for c in topk:
        if not imp[0] <= c[metric] <= imp[-1]:
            continue  # outside the swept chunk range, so nothing to read off
        chunk_ms = float(np.interp(c[metric], imp, cost))
        left = max(i for i, value in enumerate(imp) if value <= c[metric])
        right = min(i for i, value in enumerate(imp) if value >= c[metric])
        ci = None
        if left != right:
            try:
                ci = bca_gain_interval(
                    [x["total"] for x in c["latency_samples_ms"]],
                    [x["total"] for x in chunk[left]["latency_samples_ms"]],
                    [x["total"] for x in chunk[right]["latency_samples_ms"]],
                    imp[left], imp[right],
                    c[metric],
                )
            except KeyError:
                pass
        out.append({"sparsity": c["sparsity"], "importance": c[metric],
                    "topk_ms": latency(c), "chunk_ms": chunk_ms,
                    "speedup": latency(c) / chunk_ms if chunk_ms else float("nan"),
                    "speedup_bca95": ci})
    return out


class _Formatter(argparse.ArgumentDefaultsHelpFormatter,
                 argparse.RawDescriptionHelpFormatter):
    """Keep the module docstring's layout and print every default."""
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=_Formatter)
    ap.add_argument("result", help="a results.json file from run.py")
    args = ap.parse_args()

    path = args.result
    doc = load(path)
    print(f"== {path}")
    print(f"{doc['model']} on {doc['device']}, {doc['frames']} frames, "
          f"{doc['forwards']} forwards of {doc['tokens_per_frame']} tokens, "
          f"{doc.get('repeats', 1)} repeats")
    workload = doc.get("workload")
    if workload:
        print("workload: frame appending with an empty KV cache; frame logits "
              "are not computed")
    measurement = doc.get("measurement")
    if measurement:
        print(f"measurement: {measurement['summary']} "
              f"({measurement['confidence_interval']})")
    print(f"latency table {doc['profile_device'] or doc['profile']}, "
          f"reads {doc['reads']}"
          f"{order_note(doc)}")
    offload = doc.get("offload", {})
    if offload.get("enabled"):
        print(f"offload {offload['scope']}, {offload['reader_threads']} reader threads, "
              f"max request {offload['max_read_kb']} KB")
    print()
    table(doc)
    print("read ms is per frame-appending forward. Importance retained is a "
          "selection-quality proxy, not an accuracy result.")

    policies = {c["policy"] for c in doc["configs"]}
    if not {"topk", "chunk"}.issubset(policies):
        recorded = ", ".join(sorted(policies)) or "no policies"
        print("\nno matched comparison: this file records " + recorded + ".\n"
              "Run `python3 scripts/run.py --policy topk chunk ...` so both "
              "policies are recorded in one results file.")
    else:
        for metric, label in (("importance", "import%"),
                              ("first_layer_qkv_importance",
                               "first-layer qkv import%")):
            if metric != "importance" and doc.get("sparsity_profile"):
                print("\nno first-layer comparison: the layer-wise profile sets layer 0 "
                      "separately,\nso its importance does not follow the sparsity level.")
                continue
            rows = matched(doc, metric)
            if not rows:
                print("\nno matched comparison: the chunk curve does not bracket the "
                      f"top-k points on {label}.\nRun both policies over the same "
                      "sparsity levels.")
                continue
            print(f"\nat equal {label}:")
            print(f"{'top-k sp':>9s} {label:>19s} {'topk ms':>8s} {'chunk ms':>9s} "
                  f"{'speedup (95% BCa)':>20s}")
            for m in rows:
                interval = (f"{m['speedup']:.2f}x [{m['speedup_bca95'][0]:.2f}, "
                            f"{m['speedup_bca95'][1]:.2f}]"
                            if m["speedup_bca95"] else f"{m['speedup']:.2f}x")
                print(f"{m['sparsity']:9.2f} {100 * m['importance']:19.1f} "
                      f"{m['topk_ms']:8.2f} {m['chunk_ms']:9.2f} {interval:>20s}")

    print(f"\n{'policy':7s} {'sparsity':>9s} {'mean run':>9s} {'runs':>10s}")
    for c in doc["configs"]:
        print(f"{c['policy']:7s} {c['sparsity']:9.2f} {c['contiguity']:9.1f} "
              f"{c['runs']:10d}")
    print("a run is a maximal stretch of selected rows. Full histograms are in "
          "each configuration's contiguity_histogram field.")

    if doc.get("synthetic_clip"):
        print("\nthis came from a synthetic clip, so the numbers describe the "
              "example input rather than\na representative workload")


if __name__ == "__main__":
    main()
