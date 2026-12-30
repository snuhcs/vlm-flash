#!/usr/bin/env python3
"""Tune ChunkParams per weight shape on the target device (paper App. H).

The paper picks these in two stages. First it drops every configuration whose
selection overhead exceeds 2 ms, measured at sparsity 0.1 so the estimate is
the worst case, over 30 repetitions with random activation magnitudes. Then,
among what is left, it takes the lower-left of the search space: the smallest
start size and stride still feasible, because finer windows and a shorter
stride search more candidates. The pick sits just inside the feasible boundary
with a margin.

This script follows that. It sweeps (start_kb, jump_cap_kb) over the shapes you
give it and writes a JSON for ``run.py --params`` or
``ChunkPolicy(table, load_chunk_params(path))``. Run it ON the target device,
since the overhead is what decides:

    python3 scripts/tune_chunk_params.py --profile out/table.json \\
        --shapes 3584x18944 18944x3584 3584x3584 --output tuned.json

The end size comes from the latency table rather than being a separate knob,
so it follows whatever the device profile measured.

Do not skip this for a device or a model shape you have not tuned. The library
default is one generic pair for every shape; tuning measures which
row-quantized window sizes meet the selection-overhead budget on the target.
"""

import argparse
import itertools
import json
import statistics
import time

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from vlmflash import ChunkParams, LatencyTable, select_chunks  # noqa: E402


class _Formatter(argparse.ArgumentDefaultsHelpFormatter,
                 argparse.RawDescriptionHelpFormatter):
    """Keep the module docstring's layout and print every default."""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=_Formatter)
    ap.add_argument("--profile", required=True, help="latency-table JSON or bundled name")
    ap.add_argument("--shapes", nargs="+", required=True,
                    help="in_featuresxout_features pairs, e.g. 18944x3584")
    ap.add_argument("--dtype-bytes", type=int, default=2)
    ap.add_argument("--sparsity", type=float, default=0.1,
                    help="paper: 0.1, the worst case for selection overhead")
    ap.add_argument("--budget-ms", type=float, default=2.0,
                    help="selection-overhead budget per call (paper: 2 ms)")
    ap.add_argument("--margin", type=float, default=0.2,
                    help="stay this far inside the budget (paper: a small margin)")
    ap.add_argument("--grid-kb", type=int, nargs="+",
                    default=list(range(4, 68, 4)),
                    help="paper: 4 to 64 KB in 4 KB increments")
    ap.add_argument("--iters", type=int, default=30,
                    help="repetitions per configuration (paper: 30)")
    ap.add_argument("--impl", default="auto", choices=["auto", "native", "torch"])
    ap.add_argument("--output", default=None,
                    help="where to write the tuned windows, e.g. out/tuned.json")
    args = ap.parse_args()
    if args.iters < 1:
        raise SystemExit("--iters must be at least 1")

    table = LatencyTable.load(args.profile)

    results = {}
    for shape in args.shapes:
        rows, cols = (int(v) for v in shape.split("x"))
        row_kb = cols * args.dtype_bytes / 1024
        budget_rows = rows - int(rows * args.sparsity)
        g = torch.Generator().manual_seed(0)
        values = torch.rand(rows, generator=g) + 0.5

        feasible = []
        seen_row_configs = set()
        for start, jump in itertools.product(args.grid_kb, args.grid_kb):
            # KB values quantize to rows, so skip grid points that collapse to
            # an already-evaluated row-space configuration (large rows make
            # many KB settings identical).
            row_cfg = (max(1, int(start / row_kb)), max(1, int(jump / row_kb)))
            if row_cfg in seen_row_configs:
                continue
            seen_row_configs.add(row_cfg)
            params = ChunkParams(start_kb=start, jump_cap_kb=jump)
            try:
                select_chunks(values, budget_rows, row_kb, table, params, impl=args.impl)
            except ValueError:
                continue  # window range empty for this row size
            times = []
            for _ in range(args.iters):
                t0 = time.perf_counter()
                sel = select_chunks(values, budget_rows, row_kb, table, params, impl=args.impl)
                times.append((time.perf_counter() - t0) * 1000)
            overhead = statistics.median(times)
            utility = sel.sum_values / sel.est_cost_ms if sel.est_cost_ms else 0.0
            feasible.append({
                "start_kb": start, "jump_cap_kb": jump,
                "overhead_ms": round(overhead, 3),
                "est_read_ms": round(sel.est_cost_ms, 3),
                "utility": round(utility, 3),
                "rows_selected": sel.num_selected,
            })

        if not feasible:
            print(f"{shape}: no evaluable configuration (all window ranges empty "
                  f"for row_kb={row_kb}); widen --grid-kb")
            continue
        within = [f for f in feasible if f["overhead_ms"] <= args.budget_ms]
        # Stage two: the lower-left of what survived. Smaller start and stride
        # search more candidates, so the useful pick is the finest one that
        # still sits inside the budget by the safety margin.
        limit = args.budget_ms * (1.0 - args.margin)
        pool = [f for f in within if f["overhead_ms"] <= limit] or within
        if pool:
            best = min(pool, key=lambda f: (f["start_kb"] + f["jump_cap_kb"], f["start_kb"]))
        else:
            # Nothing met the budget. The finest point is by construction the
            # slowest, so fall back to the cheapest instead.
            best = min(feasible, key=lambda f: f["overhead_ms"])
        results[shape] = {"best": best, "num_feasible": len(within),
                          "num_evaluated": len(feasible)}
        print(f"{shape}: start={best['start_kb']}KB jump={best['jump_cap_kb']}KB "
              f"overhead={best['overhead_ms']}ms utility={best['utility']} "
              f"({len(within)}/{len(feasible)} configs under {args.budget_ms}ms)")
        if not within:
            print(f"  WARNING: no config met the {args.budget_ms}ms budget; "
                  f"cheapest measured reported (try impl=native or a coarser grid)")

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(results, f, indent=1)
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
