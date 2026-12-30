#!/usr/bin/env python3
"""Profile a flash device into a vlmflash latency table (paper Sec. 3.1 / App. D).

For every chunk size, reads a growing number of fixed-stride chunks from a
dummy blob until throughput plateaus; T[chunk_size] = size / saturated
throughput. Writes a ``vlmflash-latency-table-v1`` JSON usable as
``LatencyTable.from_json``.

Run ON the target device, with the blob on the flash device you want to profile:

    python3 scripts/profile_flash.py --blob /flash/vlmflash_dummy.dat \\
        --output out/table.json --device-name "Jetson Orin Nano" \\
        --flash-name "SK Hynix Gold P31"

The table ends at the smallest size reaching 99% of the peak seen in the sweep.
``--max-kb`` is an initial sweep ceiling, not a paper-specific setting: increase
it if the device is still improving near that ceiling. The paper defines its
maximum size as the first 99%-of-peak point, which is device-dependent.

Tips: pin clocks (jetson_clocks), disable swap, and expect 10 to 20 minutes.
"""

import argparse
import json
import os
import statistics
import sys
from datetime import datetime, timezone

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from vlmflash._native import native, unavailable_reason  # noqa: E402

from _lock import exclusive

ROW_KB = 1  # dummy blob rows are 1 KB, so chunk_size_rows == chunk_size_kb
NUM_CHUNKS_SCHED = [1, 2, 4, 8, 16, 28, 32, 48, 64, 96, 128, 192, 256, 384, 512]
GAP_ROWS = 32


def write_blob(path: str, size: int) -> None:
    """Create ``path`` with ``size`` random bytes if it is not already there."""
    if os.path.exists(path) and os.path.getsize(path) == size:
        return
    print(f"creating {size / 2**20:.0f} MB blob at {path}")
    parent = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
    torch.manual_seed(0)
    with open(path, "wb") as f:
        try:
            # Ask for the space up front: a blob scattered over many extents
            # would make "contiguous" reads physically non-contiguous.
            os.posix_fallocate(f.fileno(), 0, size)
        except (AttributeError, OSError):
            pass
        f.write(torch.randn(size // 2, dtype=torch.float16).view(torch.uint8).numpy().tobytes())
        f.flush()
        os.fsync(f.fileno())  # don't let writeback overlap the first measurements


def prepare_blob(path: str, num_rows: int) -> None:
    write_blob(path, num_rows * ROW_KB * 1024)


def strided_mask(num_rows: int, chunk_rows: int, num_chunks: int) -> torch.Tensor:
    mask = torch.zeros(num_rows, dtype=torch.bool)
    for i in range(num_chunks):
        start = i * (chunk_rows + GAP_ROWS)
        mask[start : start + chunk_rows] = True
    return mask


def measure(ext, blob: str, num_rows: int, sizes_kb, iters: int, warmup: int, threads: int):
    """{chunk_kb: [(num_chunks, [io_us, ...]), ...]}"""
    out = {}
    warned_direct = False
    for idx, chunk_kb in enumerate(sizes_kb):
        rows = chunk_kb // ROW_KB
        runs = []
        for num_chunks in NUM_CHUNKS_SCHED:
            if num_chunks * (rows + GAP_ROWS) > num_rows:
                continue
            mask = strided_mask(num_rows, rows, num_chunks)
            for _ in range(warmup):
                ext.read_rows(blob, mask, ROW_KB * 1024, "cpu", threads, 768 * 1024, True)
            samples = []
            for _ in range(iters):
                _, io_us, _, direct = ext.read_rows(
                    blob, mask, ROW_KB * 1024, "cpu", threads, 768 * 1024, True
                )
                samples.append(io_us)
            runs.append((num_chunks, samples))
            if not direct and not warned_direct:
                warned_direct = True
                print("WARNING: O_DIRECT unavailable on this filesystem; page cache "
                      "will inflate throughput. Results are NOT valid latency tables.")
        if not runs:
            print(f"[{idx + 1}/{len(sizes_kb)}] {chunk_kb} KB skipped "
                  f"(blob too small for one chunk+gap); increase --blob-mb")
            continue
        out[chunk_kb] = runs
        print(f"[{idx + 1}/{len(sizes_kb)}] {chunk_kb} KB done", flush=True)
    if not out:
        raise SystemExit("no chunk size fit the blob; increase --blob-mb")
    return out


def saturation_throughput(runs, chunk_kb: float) -> float:
    """Median throughput per total-IO point, then plateau detection via
    moving-average slope (< 5% of peak per MB), as in the paper pipeline."""
    points = []  # (total_io_mb, throughput_mb_s)
    for num_chunks, samples in runs:
        total_mb = num_chunks * chunk_kb / 1024
        thpt = total_mb / (statistics.median(samples) / 1e6)
        points.append((total_mb, thpt))
    points.sort()
    io_mb = [p[0] for p in points]
    thpt = [p[1] for p in points]
    if len(points) < 3:
        return thpt[-1]
    ma = [
        sum(thpt[max(0, i - 1) : i + 2]) / len(thpt[max(0, i - 1) : i + 2])
        for i in range(len(thpt))
    ]
    peak = max(thpt)
    for i in range(1, len(points)):
        slope = (ma[i] - ma[i - 1]) / (io_mb[i] - io_mb[i - 1])
        if abs(slope) < peak * 0.05:
            plateau = [t for m, t in points if m >= io_mb[i]]
            return sum(plateau) / len(plateau)
    tail = thpt[int(len(thpt) * 0.8) :]
    return sum(tail) / len(tail)


class _Formatter(argparse.ArgumentDefaultsHelpFormatter,
                 argparse.RawDescriptionHelpFormatter):
    """Keep the module docstring's layout and print every default."""

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=_Formatter)
    ap.add_argument("--blob", required=True, help="dummy file path ON the target flash device")
    ap.add_argument("--output", required=True, help="output latency-table JSON")
    ap.add_argument("--device-name", default="unknown-device")
    ap.add_argument("--flash-name", default="unknown-flash")
    ap.add_argument("--max-kb", type=int, default=512,
                    help="initial largest chunk size to profile. Increase it if "
                         "throughput is still rising near this limit")
    ap.add_argument("--step-kb", type=int, default=1, help="granularity of the size sweep")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--threads", type=int, default=8,
                    help="reader threads; must match the later flash run")
    ap.add_argument("--blob-mb", type=int, default=128)
    ap.add_argument("--no-trim", action="store_true",
                    help="keep sizes past the throughput-saturation point")
    ap.add_argument("--throughput-output", default=None,
                    help="optional CSV report of derived logical-request throughput")
    args = ap.parse_args()
    if args.iters < 1:
        raise SystemExit("--iters must be at least 1")

    ext = native()
    if ext is None:
        raise SystemExit(f"this script needs the native reader: {unavailable_reason()}")

    num_rows = args.blob_mb * 1024 // ROW_KB
    prepare_blob(args.blob, num_rows)
    sizes = list(range(1, args.max_kb + 1, args.step_kb))
    raw = measure(ext, args.blob, num_rows, sizes, args.iters, args.warmup, args.threads)

    table = {}
    for chunk_kb, runs in raw.items():
        thpt = saturation_throughput(runs, chunk_kb)
        table[chunk_kb] = (chunk_kb / 1024) / thpt * 1000  # ms

    if not args.no_trim:
        # End the table at the saturation point: the smallest size whose
        # (3-point smoothed) throughput reaches 99% of the peak (paper App. D).
        keys = sorted(table)
        raw_thpt = [(kb / 1024) / table[kb] * 1000 for kb in keys]
        thpt_by_size = {
            kb: statistics.median(raw_thpt[max(0, i - 1): i + 2])
            for i, kb in enumerate(keys)
        }
        peak = max(thpt_by_size.values())
        sat = next((kb for kb in keys if thpt_by_size[kb] >= 0.99 * peak),
                   max(table))
        table = {kb: ms for kb, ms in table.items() if kb <= sat}
        print(f"throughput saturates at {sat} KB ({peak:.0f} MB/s); table trimmed")

    doc = {
        "format": "vlmflash-latency-table-v1",
        "unit": {"key": "chunk_size_kb", "value": "latency_ms"},
        "device": args.device_name,
        "flash": args.flash_name,
        "source": "profile_flash.py",
        "metadata": {
            "producer": "scripts/profile_flash.py",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "arguments": {
                "blob": os.path.abspath(args.blob),
                "blob_policy": "random, preallocated, fsync before measurement",
                "max_kb": args.max_kb,
                "step_kb": args.step_kb,
                "iters": args.iters,
                "warmup": args.warmup,
                "chunk_schedule": NUM_CHUNKS_SCHED,
                "gap_rows": GAP_ROWS,
                "reader_threads": args.threads,
                "trim_at_saturation": not args.no_trim,
            },
            "throughput": {
                "derived_from": "latency_ms",
                "formula": "1000 * logical_request_kb / latency_ms / 1024",
                "unit": "MiB/s",
                "bytes": "logical requested bytes, before O_DIRECT alignment padding",
            },
        },
        "table": {str(k): table[k] for k in sorted(table)},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(doc, f, indent=1)
    print(f"wrote {len(table)}-entry latency table to {args.output}")
    if args.throughput_output:
        os.makedirs(os.path.dirname(os.path.abspath(args.throughput_output)), exist_ok=True)
        with open(args.throughput_output, "w") as f:
            f.write("logical_request_kb,latency_ms,logical_throughput_mib_s\n")
            for kb, ms in sorted(table.items()):
                f.write(f"{kb},{ms:.9g},{1000 * kb / ms / 1024:.9g}\n")
        print("wrote derived logical-request throughput report to "
              f"{args.throughput_output}")


if __name__ == "__main__":
    # One measurement at a time, or the two contend for the drive.
    with exclusive(" ".join(sys.argv)):
        main()
