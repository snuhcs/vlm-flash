"""The parts of scripts/ that turn records into reported numbers. No model needed."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from vlmflash import ChunkPolicy, LatencyTable, TopKPolicy, attach, enabled

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from _vlm import capturing_masks  # noqa: E402
from analyze_gain import order_note  # noqa: E402
from run import orders_for, sweep_levels  # noqa: E402


@pytest.mark.parametrize("policy", [TopKPolicy, ChunkPolicy])
def test_dense_projections_keep_their_cost_under_mask_capture(policy):
    """run.py wraps each policy, and must not lose the price of a dense read."""
    table = LatencyTable.load("orin-agx")
    model = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.Linear(256, 256))
    handle = attach(model, policy(table), include=r"^\d$",
                    sparsity=lambda name: 0.0 if name == "0" else 0.5)
    with torch.no_grad(), capturing_masks(model, handle) as masks, enabled(collect=True) as records:
        model(torch.randn(4, 256))
    assert len(records) == 2 and len(masks) == 1
    assert records[0].est_cost_ms == pytest.approx(table.read_ms(256 * 1.0))
    assert records[1].est_cost_ms > 0


def test_sweep_adds_a_chunk_level_below_the_lowest_topk_level():
    levels = sweep_levels(["topk", "chunk"], [0.3, 0.5])
    assert levels == {"topk": [0.3, 0.5], "chunk": [0.15, 0.3, 0.5]}
    # Nothing keeps more importance than a dense read, so low levels are bracketed too.
    assert sweep_levels(["topk", "chunk"], [0.1])["chunk"] == [0.0, 0.1]
    assert sweep_levels(["topk", "chunk"], [0.0, 0.2])["chunk"] == [0.0, 0.2]
    assert sweep_levels(["chunk"], [0.3]) == {"chunk": [0.3]}


def test_only_chunk_reads_reordered_weights_by_default():
    """The paper's top-k baseline keeps the original neuron order."""
    orders = {"layer": torch.arange(4)}
    assert orders_for("chunk", orders, reorder_topk=False) is orders
    assert orders_for("topk", orders, reorder_topk=False) is None
    assert orders_for("topk", orders, reorder_topk=True) is orders
    assert orders_for("chunk", None, reorder_topk=False) is None


def test_analysis_names_the_reordered_policies():
    def note(orders, **reordered):
        return order_note({"orders": orders, "configs": [
            {"policy": p} if r is None else {"policy": p, "reordered": r}
            for p, r in reordered.items()]})
    assert note(None, topk=False, chunk=False) == ""
    assert note("o.npz", topk=False, chunk=True) == ", chunk reordered"
    assert note("o.npz", topk=True, chunk=True) == ", reordered"
    assert note("o.npz", topk=None, chunk=None) == ", reordered"  # files without the field


@pytest.mark.parametrize("flags,message", [
    (["--reorder-topk"], "--reorder-topk needs --orders"),
    (["--orders", "o.npz", "--policy", "topk"], "add --reorder-topk"),
])
def test_run_rejects_an_order_that_would_not_be_used(flags, message, tmp_path):
    got = subprocess.run([sys.executable, str(SCRIPTS / "run.py"), "--output",
                          str(tmp_path / "r.json"), *flags], capture_output=True, text=True)
    assert got.returncode != 0 and message in got.stderr


def test_import_teal_keeps_the_nearest_row_of_each_layer(tmp_path):
    names = ["q", "k", "v", "o", "gate", "up", "down"]
    for layer in range(2):
        with open(tmp_path / f"m_layer_{layer}.csv", "w", newline="") as f:
            out = csv.writer(f)
            out.writerow(["effective_sparsity", *names])
            for step in range(100):
                out.writerow([step / 100 + 0.001, *(step + layer / 2 + i / 10 for i in range(7))])
    target = tmp_path / "out.json"
    run = [sys.executable, str(SCRIPTS / "import_teal.py"), "--lookup", str(tmp_path),
           "--model", "m", "--output", str(target)]
    subprocess.run(run, check=True, capture_output=True)
    doc = json.loads(target.read_text())
    assert doc["projections"] == names and len(doc["levels"]) == 18
    assert doc["levels"]["0.40"][1] == pytest.approx([40.5 + i / 10 for i in range(7)])
    (tmp_path / "m_layer_0.csv").unlink()
    assert subprocess.run(run, capture_output=True).returncode != 0
