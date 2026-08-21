#!/usr/bin/env python3
"""Find the reader thread count that maximises read throughput on a device.

Reads a fixed number of bytes as strided chunks at several chunk sizes, once
per thread count, and reports throughput. Threads set how many reads are
outstanding at once, which is related to the request-count axis of the paper's
Fig. 3 without being the same knob. Throughput rises with concurrency and then
flattens once the device or the interrupt path saturates.

    python3 scripts/sweep_threads.py --blob /flash/dummy.dat --output threads.json
"""

import argparse
import json
import os
import statistics
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from vlmflash._native import native, unavailable_reason  # noqa: E402

from profile_flash import ROW_KB, strided_mask, write_blob  # noqa: E402

from _lock import exclusive


def default_thread_list() -> list[int]:
    n = os.cpu_count() or 8
    return sorted({1, 2, 4, 6, 8, n, 2 * n})


def measure(ext, blob, mask, threads, iters, warmup):
    for _ in range(warmup):
        ext.read_rows(blob, mask, ROW_KB * 1024, "cpu", threads, 768 * 1024, True)
    samples = []
    for _ in range(iters):
        _, io_us, _, direct = ext.read_rows(
            blob, mask, ROW_KB * 1024, "cpu", threads, 768 * 1024, True
        )
        samples.append(io_us)
    return statistics.median(samples), direct


class _Formatter(argparse.ArgumentDefaultsHelpFormatter,
                 argparse.RawDescriptionHelpFormatter):
    """Keep the module docstring's layout and print every default."""

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=_Formatter)
    ap.add_argument("--blob", required=True, help="dummy file path ON the target flash device")
    ap.add_argument("--threads-list", type=int, nargs="+", default=default_thread_list())
    ap.add_argument("--chunk-kb", type=int, nargs="+", default=[4, 16, 64, 256])
    ap.add_argument("--total-mb", type=int, default=None,
                    help="MB read per measurement (default: a quarter of the blob)")
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--blob-mb", type=int, default=128)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    if args.iters < 1:
        raise SystemExit("--iters must be at least 1")

    ext = native()
    if ext is None:
        raise SystemExit(f"this script needs the native reader: {unavailable_reason()}")

    num_rows = args.blob_mb * 1024 // ROW_KB
    write_blob(args.blob, num_rows * ROW_KB * 1024)
    # Each chunk carries a 32-row gap, so a measurement can never read more
    # than about half the blob. Keep well inside that.
    if args.total_mb is None:
        args.total_mb = max(1, args.blob_mb // 4)

    results = {}
    direct = True
    header = "chunk KB " + "".join(f"{t:>8d}" for t in args.threads_list)
    print(f"throughput MB/s, {args.total_mb} MB per measurement, {os.cpu_count()} cores\n")
    print(header)
    for chunk_kb in args.chunk_kb:
        chunk_rows = chunk_kb // ROW_KB
        num_chunks = (args.total_mb * 1024) // chunk_kb
        if num_chunks * (chunk_rows + 32) > num_rows:
            print(f"{chunk_kb:8d}  (skipped: {args.total_mb} MB of {chunk_kb} KB chunks "
                  f"does not fit a {args.blob_mb} MB blob; raise --blob-mb)")
            continue
        mask = strided_mask(num_rows, chunk_rows, num_chunks)
        row = {}
        line = f"{chunk_kb:8d} "
        for threads in args.threads_list:
            io_us, direct = measure(ext, args.blob, mask, threads, args.iters, args.warmup)
            mb_s = (num_chunks * chunk_kb / 1024) / (io_us / 1e6)
            row[threads] = mb_s
            line += f"{mb_s:8.0f}"
        results[chunk_kb] = row
        best = max(row, key=row.get)
        print(line + f"   best={best}")

    if not direct:
        print("\nWARNING: O_DIRECT unavailable; the page cache makes these numbers meaningless.")

    if not results:
        print("\nno chunk size fit the blob; raise --blob-mb or lower --total-mb")

    if results:
        # Rank by the mean of per-chunk-size throughput normalised to that
        # size's best, so no single chunk size dominates the choice.
        score = {t: 0.0 for t in args.threads_list}
        for row in results.values():
            peak = max(row.values())
            for t, v in row.items():
                score[t] += v / peak / len(results)
        ranked = sorted(score.items(), key=lambda kv: -kv[1])
        print("\noverall (1.00 = best at every chunk size):")
        for t, s in ranked:
            print(f"  {t:3d} threads  {s:.3f}")
        print(f"\nbest overall: {ranked[0][0]} threads")

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(
                {
                    "cores": os.cpu_count(),
                    "total_mb": args.total_mb,
                    "throughput_mb_s": {str(k): {str(t): v for t, v in r.items()}
                                        for k, r in results.items()},
                    "best": ranked[0][0] if results else None,
                },
                f,
                indent=1,
            )
        print(f"wrote {args.output}")


if __name__ == "__main__":
    # One measurement at a time, or the two contend for the drive.
    with exclusive(" ".join(sys.argv)):
        main()
