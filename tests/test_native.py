"""Native extension: exact agreement with the pure-PyTorch path, and
correctness of the O_DIRECT masked row reader.

Skipped when the extension cannot be JIT-compiled (no C++ toolchain).
"""

import pytest
import torch

from vlmflash import ChunkParams, LatencyTable, select_chunks
from vlmflash._native import native

ext = native()
pytestmark = pytest.mark.skipif(ext is None, reason="native extension unavailable")


@pytest.fixture(scope="module")
def table():
    return LatencyTable.bundled("orin-agx")


@pytest.mark.parametrize(
    "n,row_kb,params",
    [
        (18944, 7.0, ChunkParams(start_kb=56, jump_cap_kb=16)),
        (3584, 37.0, ChunkParams(start_kb=44, jump_cap_kb=24)),
        (4096, 8.0, ChunkParams(start_kb=36, jump_cap_kb=1)),
        (4864, 1.75, ChunkParams()),
    ],
)
def test_native_matches_torch_exactly(table, n, row_kb, params):
    """Both implementations compute identical scores and use a stable sort,
    so the selected masks must be bit-identical."""
    for trial in range(5):
        g = torch.Generator().manual_seed(trial)
        values = torch.rand(n, generator=g) + 0.1
        budget = int(n * 0.6)
        ours = select_chunks(values, budget, row_kb, table, params, impl="torch")
        theirs = select_chunks(values, budget, row_kb, table, params, impl="native")
        assert torch.equal(ours.mask, theirs.mask), f"trial {trial}"
        assert theirs.sum_values == pytest.approx(ours.sum_values, rel=1e-6)
        assert theirs.est_cost_ms == pytest.approx(ours.est_cost_ms, rel=1e-9)


def test_native_tiny_input_empty(table):
    sel = select_chunks(torch.rand(4), 2, 1.0, table, impl="native")
    assert sel.num_selected == 0


def _write_blob(tmp_path, rows, out_features, dtype=torch.float32, name="w.dat"):
    g = torch.Generator().manual_seed(0)
    w = torch.randn(rows, out_features, generator=g).to(dtype)
    path = tmp_path / name
    w.view(torch.uint8).numpy().tofile(path)
    return path, w


@pytest.mark.parametrize("out_features", [128, 100])  # 512B rows / misaligned 400B rows
def test_read_rows_roundtrip(tmp_path, out_features):
    rows = 257
    path, w = _write_blob(tmp_path, rows, out_features)
    row_bytes = out_features * 4
    g = torch.Generator().manual_seed(1)
    for trial in range(3):
        mask = torch.rand(rows, generator=g) < 0.4
        raw, io_us, upload_us, _ = ext.read_rows(str(path), mask, row_bytes, "cpu", 4, 4096, True)
        got = raw.view(torch.float32)
        assert torch.equal(got, w[mask])
        assert io_us >= 0 and upload_us == 0


def test_read_rows_last_row_misaligned(tmp_path):
    """The aligned read window of the final row crosses EOF; the short read
    must still cover the requested bytes instead of erroring or padding."""
    path, w = _write_blob(tmp_path, rows=33, out_features=100)
    mask = torch.zeros(33, dtype=torch.bool)
    mask[-1] = True
    raw, *_ = ext.read_rows(str(path), mask, 400, "cpu", 2, 4096, True)
    assert torch.equal(raw.view(torch.float32), w[-1:])


def test_read_rows_empty_mask(tmp_path):
    path, _ = _write_blob(tmp_path, rows=8, out_features=128)
    raw, io_us, _, _ = ext.read_rows(str(path), torch.zeros(8, dtype=torch.bool), 512, "cpu", 2, 4096, True)
    assert raw.shape == (0, 512) and io_us == 0


def test_read_rows_missing_file(tmp_path):
    with pytest.raises(RuntimeError, match="open"):
        ext.read_rows(str(tmp_path / "nope.dat"), torch.ones(4, dtype=torch.bool), 512, "cpu", 2, 4096, True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_read_rows_to_cuda(tmp_path):
    path, w = _write_blob(tmp_path, rows=64, out_features=128)
    mask = torch.zeros(64, dtype=torch.bool)
    mask[10:20] = True
    mask[40] = True
    raw, io_us, upload_us, _ = ext.read_rows(str(path), mask, 512, "cuda", 4, 4096, True)
    assert raw.is_cuda and upload_us > 0
    assert torch.equal(raw.view(torch.float32).cpu(), w[mask])
