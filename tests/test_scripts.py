"""The parts of scripts/ that turn records into reported numbers. No model needed."""
import sys
from pathlib import Path

import pytest
import torch

from vlmflash import ChunkPolicy, LatencyTable, TopKPolicy, attach, enabled

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from _vlm import capturing_masks  # noqa: E402
from run import sweep_levels  # noqa: E402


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
