#!/usr/bin/env python3
"""Validate a latency table against real reads (paper Fig. 5, synthetic).

Generates random-scatter and structured-chunk masks, estimates their read
latency with the table (contiguity distribution -> sum of T[s]) and
measures the actual read on this machine's flash device, then reports correlation.
Needs no model. It checks whether the profile tracks read patterns on the
target device.

    python3 scripts/validate_latency_model.py --blob /flash/vlmflash_dummy.dat \\
        --profile out/table.json
"""

import argparse
import json
import math
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from vlmflash import LatencyTable  # noqa: E402
from vlmflash._native import native, unavailable_reason  # noqa: E402

from profile_flash import prepare_blob  # noqa: E402

from _lock import exclusive

ROW_KB = 1


def masks(num_rows: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for density in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5):
        out.append((f"random d={density}", torch.rand(num_rows, generator=g) < density))
    for chunk in (4, 16, 48, 96, 192):
        for gap in (32, 128, 512):
            m = torch.zeros(num_rows, dtype=torch.bool)
            step = chunk + gap
            for s in range(0, num_rows - chunk, step):
                m[s : s + chunk] = True
            out.append((f"chunks {chunk}KB gap {gap}KB", m))
    return out


class _Formatter(argparse.ArgumentDefaultsHelpFormatter,
                 argparse.RawDescriptionHelpFormatter):
    """Keep the module docstring's layout and print every default."""

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=_Formatter)
    ap.add_argument("--blob", required=True)
    ap.add_argument("--profile", required=True, help="latency-table JSON or bundled name")
    ap.add_argument("--iters", type=int, default=30,
                    help="the paper repeats each latency measurement 30x")
    ap.add_argument("--threads", type=int, default=6,
                    help="reader threads; match the profile and flash run")
    ap.add_argument("--blob-mb", type=int, default=128)
    ap.add_argument("--output", default=None, help="also write the points as JSON")
    args = ap.parse_args()
    if args.iters < 1:
        raise SystemExit("--iters must be at least 1")

    ext = native()
    if ext is None:
        raise SystemExit(f"this script needs the native reader: {unavailable_reason()}")
    table = LatencyTable.load(args.profile)

    num_rows = args.blob_mb * 1024 // ROW_KB
    prepare_blob(args.blob, num_rows)

    pairs, points = [], []
    print(f"{'mask':24s} {'rows':>8s} {'est_ms':>8s} {'real_ms':>8s} {'ratio':>6s}")
    for name, mask in masks(num_rows):
        est = table.mask_elat_ms(mask, ROW_KB)
        samples = []
        for i in range(args.iters + 3):
            _, io_us, _, direct = ext.read_rows(
                args.blob, mask, ROW_KB * 1024, "cpu", args.threads, 768 * 1024, True
            )
            if i >= 3:  # warmup
                samples.append(io_us / 1000)
        real = statistics.median(samples)
        pairs.append((est, real))
        points.append({"mask": name, "rows": int(mask.sum()),
                       "est_ms": round(est, 4), "real_ms": round(real, 4)})
        print(f"{name:24s} {int(mask.sum()):8d} {est:8.2f} {real:8.2f} {real / est:6.2f}")
    if not direct:
        print("WARNING: O_DIRECT unavailable; measurements include page cache.")

    xs, ys = zip(*pairs)
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    cov = sum((x - mx) * (y - my) for x, y in pairs)
    r = cov / math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    print(f"\nPearson r = {r:.4f} (R^2 = {r * r:.4f}) over {len(pairs)} patterns")
    print("A near-linear relation (even with a proportional offset) is what the "
          "greedy selection needs; see paper Sec. 3.1.")

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w") as f:
            json.dump({"profile": table.meta, "row_kb": ROW_KB, "threads": args.threads,
                       "direct_io": bool(direct), "pearson_r": r, "r_squared": r * r,
                       "points": points}, f, indent=1)
        print(f"wrote {args.output}")


if __name__ == "__main__":
    # One measurement at a time, or the two contend for the drive.
    with exclusive(" ".join(sys.argv)):
        main()
