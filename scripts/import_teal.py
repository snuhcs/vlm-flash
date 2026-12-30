#!/usr/bin/env python3
"""Turn a TEAL lookup directory into a layer-wise sparsity file.

    python3 scripts/import_teal.py --lookup lookup/my-model/profiled \\
        --model my-model --output configs/teal-my-model.json

TEAL (https://github.com/FasterDecoding/TEAL) writes one CSV per layer. Each row
is one step of its greedy search: an overall ``effective_sparsity`` and the
sparsity of the q, k, v, o, gate, up and down projections that reaches it. This
keeps the row nearest each overall level, which is how the paper picked them,
for ``run.py --sparsity-profile`` and ``vlmflash.layerwise_sparsity``.
"""

import argparse
import csv
import glob
import json
import os
import re

PROJECTIONS = ["q", "k", "v", "o", "gate", "up", "down"]
LEVELS = [round(0.05 * i, 2) for i in range(1, 19)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lookup", required=True, help="directory with *layer_NN.csv files")
    ap.add_argument("--model", required=True, help="model name to record in the file")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    layers = {}
    for path in glob.glob(os.path.join(args.lookup, "*layer_*.csv")):
        with open(path) as f:
            layers[int(re.search(r"layer_(\d+)\.csv$", path)[1])] = list(csv.DictReader(f))
    if sorted(layers) != list(range(len(layers))) or not layers:
        raise SystemExit(f"{args.lookup} does not hold one CSV per layer")

    levels = {}
    for level in LEVELS:
        picked = []
        for layer in range(len(layers)):
            row = min(layers[layer], key=lambda r: abs(float(r["effective_sparsity"]) - level))
            if abs(float(row["effective_sparsity"]) - level) > 0.03:
                raise SystemExit(f"layer {layer} has no row near level {level}")
            # Unrounded: row budgets truncate, so a lost digit moves them by one row.
            picked.append([float(row[p]) for p in PROJECTIONS])
        levels[f"{level:.2f}"] = picked

    body = ",\n".join(
        f'  "{k}": [\n' + ",\n".join("   " + json.dumps(r) for r in v) + "\n  ]"
        for k, v in levels.items())
    with open(args.output, "w") as f:
        f.write(f'{{\n "model": {json.dumps(args.model)},\n "source": "TEAL profiling",\n'
                f' "projections": {json.dumps(PROJECTIONS)},\n "levels": {{\n{body}\n }}\n}}\n')
    print(f"wrote {args.output}: {len(layers)} layers, {len(levels)} levels")


if __name__ == "__main__":
    main()
