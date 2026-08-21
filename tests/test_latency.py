import json

import pytest
import torch

from vlmflash import LatencyTable, bundled_profiles


@pytest.fixture(params=bundled_profiles())
def table(request):
    return LatencyTable.bundled(request.param)


def test_bundled_profiles_discovered():
    assert set(bundled_profiles()) == {"orin-agx", "orin-nano"}


def test_bundled_profiles_load(table):
    assert table.max_kb in (255, 350)
    assert table.chunk_ms(1) > 0
    assert table.meta.get("flash")


def test_exact_hit_and_fallback(table):
    exact = table.chunk_ms(table.max_kb)
    assert exact == pytest.approx(table.as_dict()[table.max_kb])
    # Beyond the table: nearest-key linear scaling.
    extrapolated = table.chunk_ms(table.max_kb * 2)
    assert extrapolated == pytest.approx(exact * 2, rel=0.5)
    # Fractional sizes below the smallest key scale down from it.
    assert table.chunk_ms(0.5) == pytest.approx(table.chunk_ms(1) * 0.5)


def test_chunk_ms_rejects_nonpositive(table):
    with pytest.raises(ValueError):
        table.chunk_ms(0)


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {0: 1.0},
        {-3: 1.0},
        {4: 0.0},
        {4: -1.0},
        {4: float("nan")},
        {4: float("inf")},
    ],
)
def test_rejects_degenerate_tables(bad):
    with pytest.raises(ValueError):
        LatencyTable(bad)


def test_contiguity_histogram():
    mask = torch.tensor([1, 1, 0, 1, 0, 0, 1, 1, 1], dtype=torch.bool)
    hist = LatencyTable.contiguity_histogram(mask)
    assert hist == {2: 1, 1: 1, 3: 1}
    assert LatencyTable.contiguity_histogram(torch.zeros(8, dtype=torch.bool)) == {}
    assert LatencyTable.contiguity_histogram(torch.ones(8, dtype=torch.bool)) == {8: 1}


def test_contiguity_histogram_nonbool_and_2d():
    # Nonzero counts as selected, regardless of dtype or value.
    mask = torch.tensor([2, 5, 0, -1], dtype=torch.int64)
    assert LatencyTable.contiguity_histogram(mask) == {2: 1, 1: 1}
    # Multi-dimensional masks are flattened.
    mask2d = torch.tensor([[True, True], [False, True]])
    assert LatencyTable.contiguity_histogram(mask2d) == {2: 1, 1: 1}


def test_mask_elat_prefers_contiguity(table):
    """Same row count, contiguous mask must cost no more than scattered."""
    n, k = 512, 64
    contiguous = torch.zeros(n, dtype=torch.bool)
    contiguous[:k] = True
    scattered = torch.zeros(n, dtype=torch.bool)
    scattered[::(n // k)] = True
    row_kb = 7.0
    assert table.mask_elat_ms(contiguous, row_kb) < table.mask_elat_ms(scattered, row_kb)


def test_mask_elat_fractional_row_size(table):
    """Row sizes that are not whole KB (e.g. 896*2/1024 = 1.75) must work."""
    mask = torch.zeros(64, dtype=torch.bool)
    mask[:8] = True
    assert table.mask_elat_ms(mask, 1.75) > 0


def test_from_json_rejects_wrong_format(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"format": "something-else", "table": {"1": 0.1}}))
    with pytest.raises(ValueError, match="format"):
        LatencyTable.from_json(p)
