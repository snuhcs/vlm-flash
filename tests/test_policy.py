import json
import warnings
from pathlib import Path

import pytest
import torch

from vlmflash import (
    ChunkParams,
    ChunkPolicy,
    LatencyTable,
    load_chunk_params,
    select_chunks,
    select_topk,
)


@pytest.fixture(scope="module")
def table():
    return LatencyTable.bundled("orin-agx")


# Representative (num_rows, row_size_kb) pairs from the paper's models:
# 7B down-proj input (18944 rows x 7 KB), 7B gate/up input (3584 x 37 KB),
# a mid-size square (4096 x 8 KB), and the 0.5B fractional-KB row case
# (hidden 896 -> 896*2/1024 = 1.75 KB).
SHAPES = [(18944, 7.0), (3584, 37.0), (4096, 8.0), (4864, 1.75)]


@pytest.mark.parametrize("n,row_kb", SHAPES)
@pytest.mark.parametrize("sparsity", [0.3, 0.5, 0.7])
def test_budget_and_shape_invariants(table, n, row_kb, sparsity):
    torch.manual_seed(0)
    values = torch.rand(n)
    budget = int(n * (1 - sparsity))
    sel = select_chunks(values, budget, row_kb, table)
    assert sel.mask.shape == (n,) and sel.mask.dtype == torch.bool
    assert sel.num_selected <= budget
    # The greedy pass should come close to the budget on smooth inputs.
    assert sel.num_selected >= 0.8 * budget
    assert sel.sum_values == pytest.approx(float(values[sel.mask].sum()), rel=1e-5)
    assert sel.est_cost_ms > 0


def test_zero_budget(table):
    sel = select_chunks(torch.rand(100), 0, 7.0, table)
    assert sel.num_selected == 0 and sel.est_cost_ms == 0.0


def test_tiny_input_returns_empty(table):
    """When every candidate window exceeds n, nothing can be selected."""
    sel = select_chunks(torch.rand(4), 2, 1.0, table)
    assert sel.num_selected == 0
    assert sel.est_cost_ms == 0.0 and sel.sum_values == 0.0


def test_budget_below_smallest_window_is_empty(table):
    """Documented undershoot: no window fits a budget smaller than the
    smallest candidate, so nothing is selected."""
    # start_kb=56, row 7KB -> smallest window is 8 rows, budget is 4.
    sel = select_chunks(torch.rand(4096), 4, 7.0, table, ChunkParams(start_kb=56))
    assert sel.num_selected == 0


def test_batch_dim_squeezed(table):
    values = torch.rand(1, 4096)
    sel = select_chunks(values, 1024, 8.0, table)
    assert sel.mask.shape == (4096,)
    with pytest.raises(ValueError, match="1-D"):
        select_chunks(torch.rand(2, 4096), 1024, 8.0, table)


def test_rejects_nonfinite_values(table):
    values = torch.rand(4096)
    values[17] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        select_chunks(values, 1024, 8.0, table)


def test_deterministic(table):
    values = torch.rand(4096, generator=torch.Generator().manual_seed(7))
    a = select_chunks(values, 2048, 8.0, table)
    b = select_chunks(values, 2048, 8.0, table)
    assert torch.equal(a.mask, b.mask)


def test_finds_concentrated_importance(table):
    """All importance lives in one contiguous block: the block must be chosen."""
    n = 4096
    values = torch.full((n,), 1e-4)
    values[1000:1512] = 10.0
    sel = select_chunks(values, 512, 8.0, table)
    assert values[sel.mask].sum() / values.sum() > 0.9


def test_chunk_beats_topk_on_estimated_latency(table):
    """At equal row budget on smooth importance, chunked masks must be much
    cheaper to read than scattered top-k masks (the paper's core claim)."""
    torch.manual_seed(1)
    n, row_kb = 18944, 7.0
    values = (torch.rand(n) + 0.5)  # smooth, VLM-like
    budget = n // 2
    chunked = select_chunks(values, budget, row_kb, table)
    topk = select_topk(values, budget, row_kb, table)
    elat_chunked = table.mask_elat_ms(chunked.mask, row_kb)
    assert topk.est_cost_ms == pytest.approx(table.mask_elat_ms(topk.mask, row_kb))
    assert elat_chunked < 0.5 * topk.est_cost_ms


def test_topk_invariants():
    values = torch.tensor([0.1, 5.0, 0.2, 4.0, 0.3])
    sel = select_topk(values, 2)
    assert sel.mask.tolist() == [False, True, False, True, False]
    assert sel.sum_values == pytest.approx(9.0)
    assert sel.est_cost_ms is None  # no latency model without a table


def test_rejects_bad_args(table):
    with pytest.raises(ValueError):
        select_chunks(torch.rand(10), 11, 7.0, table)
    with pytest.raises(ValueError):
        select_chunks(torch.rand(10), 5, -1.0, table)
    with pytest.raises(ValueError, match="end_kb"):
        select_chunks(torch.rand(10), 5, 7.0, table, ChunkParams(start_kb=64, end_kb=64))
    with pytest.raises(ValueError, match=r"2 \* row_size_kb"):
        # end_kb > start_kb but both truncate to the same row count.
        select_chunks(torch.rand(10), 5, 64.0, table, ChunkParams(start_kb=64, end_kb=65))




def test_window_pricing_uses_fractional_kb(table):
    """Windows are priced at their exact KB size, matching mask_elat_ms."""
    row_kb = 1.75  # 0.5B hidden-896 case
    assert table.read_ms(row_kb) != table.chunk_ms(1)
    assert table.read_ms(row_kb) == pytest.approx(table.chunk_ms(row_kb))
    # Sub-block reads are floored at the smallest profiled size, not scaled down.
    assert table.read_ms(0.25) == table.chunk_ms(1)


def test_isolated_chunk_cost_matches_mask_estimate(table):
    """With non-adjacent chunks the greedy cost and mask_elat_ms agree."""
    row_kb = 1.75
    values = torch.rand(4096)
    sel = select_chunks(values, 2048, row_kb, table)
    hist = LatencyTable.contiguity_histogram(sel.mask)
    if len(hist) == sum(hist.values()):  # no two selected chunks merged
        assert sel.est_cost_ms == pytest.approx(table.mask_elat_ms(sel.mask, row_kb))


def test_automatic_table_bound_clamps_to_one_row():
    """Desktop-style short tables still produce a usable automatic sweep."""
    table = LatencyTable({1: 0.1, 32: 0.2, 64: 0.3})
    values = torch.rand(32)
    with pytest.warns(RuntimeWarning, match="one-row candidate window"):
        selection = select_chunks(values, 8, 37.0, table)
    assert selection.num_selected == 8

    # The warning is once per row-size/table-bound pair.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        select_chunks(values, 8, 37.0, table)


def test_explicit_short_table_bound_still_raises():
    table = LatencyTable({1: 0.1, 32: 0.2, 64: 0.3})
    with pytest.raises(ValueError, match=r"74 KB \(2 \* row_size_kb\)"):
        select_chunks(torch.rand(32), 8, 37.0, table, ChunkParams(end_kb=65))


# Rows, columns, then chunk_sz and jump_cap for the AGX and the Nano, in the paper's order.
TABLE_2 = """
3584 3584 20 20 24 36
8960 1536 16 16 20 20
896 4864 8 8 8 8
4096 1024 12 12 16 16
3584 18944 8 8 8 8
4096 4096 20 20 24 24
18944 3584 32 32 36 36
1536 1536 16 12 16 12
1536 256 8 8 8 8
896 128 8 8 8 8
14336 4096 32 32 40 36
4864 896 12 16 20 16
3584 512 8 12 8 12
896 896 8 8 8 8
4096 14336 8 8 8 8
1536 8960 8 8 8 8
"""


def test_bundled_chunk_params_are_table_2():
    agx, nano = load_chunk_params("orin-agx"), load_chunk_params("orin-nano")
    for line in TABLE_2.strip().splitlines():
        rows, cols, *windows = (int(v) for v in line.split())
        row_kb = cols * 2 / 1024
        assert agx(rows, row_kb) == ChunkParams(start_kb=windows[0], jump_cap_kb=windows[1])
        assert nano(rows, row_kb) == ChunkParams(start_kb=windows[2], jump_cap_kb=windows[3])
    assert agx(123, 7.0) == ChunkParams()  # a shape the paper does not list
    with pytest.raises(ValueError, match="orin-nano"):
        load_chunk_params("orin-agz")


def test_config_files_agree_with_the_bundled_params():
    bundled = load_chunk_params("orin-agx")
    for path in (Path(__file__).parents[1] / "configs").glob("paper-agx-*.json"):
        from_file = load_chunk_params(path)
        for key in json.loads(path.read_text()):
            rows, cols = (int(v) for v in key.split("x"))
            assert from_file(rows, cols * 2 / 1024) == bundled(rows, cols * 2 / 1024)


def test_chunk_policy_rejects_unknown_impl(table):
    """A typo in impl should surface at construction, not mid-forward."""
    with pytest.raises(ValueError, match="impl must be"):
        ChunkPolicy(table, impl="nativ")
