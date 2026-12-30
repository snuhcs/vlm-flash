"""Flash mode end-to-end: offload -> masked row reads -> matching outputs.

Skipped when the native extension cannot be built.
"""

import pytest
import torch

import vlmflash
from vlmflash import ChunkPolicy, LatencyTable, attach, enabled, offload
from vlmflash._native import native

from test_linear import INCLUDE, TinyModel

pytestmark = pytest.mark.skipif(native() is None, reason="native extension unavailable")


@pytest.fixture
def table():
    return LatencyTable.bundled("orin-agx")


@pytest.fixture
def x():
    return torch.randn(1, 10, 64, generator=torch.Generator().manual_seed(1))


def build(seed=0):
    torch.manual_seed(seed)
    return TinyModel().eval()


def test_flash_matches_simulate_and_dense(tmp_path, table, x):
    model = build()
    dense_ref = model(x)

    handle = attach(model, ChunkPolicy(table), include=INCLUDE, sparsity=0.5)
    with enabled():
        simulate_ref = model(x)

    offload(handle, tmp_path / "w")
    # Weights are gone from memory...
    assert all("proj.weight" not in k for k in model.state_dict())
    # ...but dense compute (outside enabled()) still matches by reading all rows.
    assert torch.allclose(model(x), dense_ref, atol=1e-5)
    # And sparsified compute matches the simulate path exactly at the math
    # level (same masks, compacted matmul instead of zeroed matmul).
    with enabled(collect=True) as records:
        flash_out = model(x)
    assert torch.allclose(flash_out, simulate_ref, atol=1e-5)
    assert all(r.io_us is not None and r.io_us >= 0 for r in records)


def test_offload_reuses_existing_dump(tmp_path, table, x):
    m1 = build()
    h1 = attach(m1, ChunkPolicy(table), include=INCLUDE, sparsity=0.5)
    offload(h1, tmp_path / "w")

    m2 = build()  # same seed -> same weights
    h2 = attach(m2, ChunkPolicy(table), include=INCLUDE, sparsity=0.5)
    offload(h2, tmp_path / "w")  # must reuse, not rewrite
    with enabled():
        a = m1(x)
        b = m2(x)
    assert torch.equal(a, b)


def test_full_backbone_offload_streams_non_projection_parameters(tmp_path, table, x):
    """The default streams whatever is not vision side, LM head or KV cache."""
    model = build()
    ref = model(x)
    handle = attach(model, ChunkPolicy(table), include=INCLUDE)
    offload(handle, tmp_path / "w")
    assert "head.weight" not in model.state_dict()
    assert "head.bias" not in model.state_dict()
    with enabled(collect=True) as records:
        sparse = model(x)
    assert sparse.shape == ref.shape
    sparse_only_us = sum(record.io_us or 0.0 for record in records)
    assert handle.read_io_us(records) > sparse_only_us
    handle.detach()
    assert torch.allclose(model(x), ref, atol=1e-5)


def test_projection_only_offload_keeps_other_parameters_resident(tmp_path, table):
    model = build()
    handle = attach(model, ChunkPolicy(table), include=INCLUDE)
    offload(handle, tmp_path / "w", full_backbone=False)
    assert "head.weight" in model.state_dict()


def test_full_backbone_offload_keeps_vision_parameters_resident(tmp_path, table):
    model = build()
    model.vision_tower = torch.nn.Linear(64, 64)
    model.multi_modal_projector = torch.nn.Linear(64, 64)
    model.image_newline = torch.nn.Parameter(torch.randn(64))
    handle = attach(model, ChunkPolicy(table), include=INCLUDE)
    offload(handle, tmp_path / "w")
    assert "vision_tower.weight" in model.state_dict()
    assert "multi_modal_projector.weight" in model.state_dict()
    assert "image_newline" in model.state_dict()


def test_full_backbone_offload_keeps_lm_head_resident(tmp_path, table):
    """Paper Appendix L: vision encoder, LM head and KV cache stay in memory."""
    model = build()
    model.lm_head = torch.nn.Linear(64, 64, bias=False)
    handle = attach(model, ChunkPolicy(table), include=INCLUDE)
    offload(handle, tmp_path / "w")
    assert "lm_head.weight" in model.state_dict()


def test_offload_does_not_stream_an_embedding_tied_to_the_lm_head(tmp_path, table):
    model = build()
    model.embed_tokens = torch.nn.Embedding(64, 64)
    model.lm_head = torch.nn.Linear(64, 64, bias=False)
    model.lm_head.weight = model.embed_tokens.weight
    handle = attach(model, ChunkPolicy(table), include=INCLUDE)
    offload(handle, tmp_path / "w")
    assert model.embed_tokens.weight is model.lm_head.weight
    model.embed_tokens(torch.arange(4))
    assert handle.extra_io_us == 0.0


def test_zero_sparsity_reads_are_counted(tmp_path, table, x):
    """Layer-wise profiles leave some projections dense; their reads still cost."""
    model = build()
    handle = attach(model, ChunkPolicy(table), include=INCLUDE,
                    sparsity=lambda name: 0.5 if "mlp" in name else 0.0)
    offload(handle, tmp_path / "w")
    with enabled(collect=True) as records:
        model(x)
    assert len(records) == len(handle.names)
    dense = [r for r in records if "self_attn" in r.module]
    assert dense and all(r.num_selected == r.num_rows for r in dense)
    assert all(r.sum_values == r.total_values and r.est_cost_ms > 0 for r in dense)
    assert all(r.io_us is not None for r in records)


def test_offload_rejects_incompatible_dump(tmp_path, table):
    m1 = build()
    h1 = attach(m1, ChunkPolicy(table), include=INCLUDE)
    offload(h1, tmp_path / "w")

    class Other(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList(
                [torch.nn.ModuleDict({"mlp": torch.nn.ModuleDict({"up_proj": torch.nn.Linear(32, 32)})})]
            )

    h2 = attach(Other(), ChunkPolicy(table), include=r"up_proj$")
    with pytest.raises(ValueError, match="incompatible"):
        offload(h2, tmp_path / "w")


def test_detach_restores_weights_from_flash(tmp_path, table, x):
    model = build()
    ref = model(x)
    handle = attach(model, ChunkPolicy(table), include=INCLUDE)
    offload(handle, tmp_path / "w")
    handle.detach()
    assert torch.allclose(model(x), ref, atol=1e-6)
    assert all(isinstance(m, torch.nn.Linear) and not isinstance(m, vlmflash.SparseLinear)
               for n, m in model.named_modules() if n.endswith("_proj"))


def test_offload_twice_rejected(tmp_path, table):
    model = build()
    handle = attach(model, ChunkPolicy(table), include=INCLUDE)
    offload(handle, tmp_path / "w")
    with pytest.raises(RuntimeError, match="already in flash mode"):
        offload(handle, tmp_path / "w2")


def test_offload_rejects_same_shape_different_weights(tmp_path, table):
    m1 = build(seed=0)
    h1 = attach(m1, ChunkPolicy(table), include=INCLUDE)
    offload(h1, tmp_path / "w")
    m2 = build(seed=99)  # same shapes, different weights
    h2 = attach(m2, ChunkPolicy(table), include=INCLUDE)
    with pytest.raises(ValueError, match="incompatible"):
        offload(h2, tmp_path / "w")


def test_offload_detached_handle_raises(tmp_path, table):
    m = build()
    h = attach(m, ChunkPolicy(table), include=INCLUDE)
    h.detach()
    with pytest.raises(ValueError, match="no attached modules"):
        offload(h, tmp_path / "w")


def test_flash_with_reordering(tmp_path, table, x):
    """Reordering permutes weight columns, so flash mode has to dump and read
    back the permuted layout consistently."""
    model = build()
    dense_ref = model(x)
    g = torch.Generator().manual_seed(5)
    orders = {
        name: torch.randperm(m.in_features, generator=g)
        for name, m in model.named_modules()
        if isinstance(m, torch.nn.Linear) and "proj" in name
    }
    handle = attach(model, ChunkPolicy(table), include=INCLUDE, sparsity=0.5, orders=orders)
    with enabled():
        simulate = model(x)
    offload(handle, tmp_path / "w")
    assert torch.allclose(model(x), dense_ref, atol=1e-5)   # dense path
    with enabled():
        assert torch.allclose(model(x), simulate, atol=1e-5)
    handle.detach()
    assert torch.allclose(model(x), dense_ref, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_detach_from_flash_restores_on_device(tmp_path, table):
    """Weights read back from disk must land on the module's original device."""
    model = build().cuda()
    xc = torch.randn(1, 10, 64, generator=torch.Generator().manual_seed(1)).cuda()
    ref = model(xc)
    handle = attach(model, ChunkPolicy(table), include=INCLUDE)
    offload(handle, tmp_path / "w")
    handle.detach()
    assert all(p.is_cuda for p in model.parameters())
    assert torch.allclose(model(xc), ref, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_detach_from_flash_with_orders_on_device(tmp_path, table):
    model = build().cuda()
    xc = torch.randn(1, 10, 64, generator=torch.Generator().manual_seed(1)).cuda()
    ref = model(xc)
    g = torch.Generator().manual_seed(5)
    orders = {
        name: torch.randperm(m.in_features, generator=g)
        for name, m in model.named_modules()
        if isinstance(m, torch.nn.Linear) and "proj" in name
    }
    handle = attach(model, ChunkPolicy(table), include=INCLUDE, orders=orders)
    offload(handle, tmp_path / "w")
    handle.detach()
    assert torch.allclose(model(xc), ref, atol=1e-4)


def test_offload_rejects_incomplete_dump(tmp_path, table):
    """A missing .dat must be caught before the weights are dropped."""
    m1 = build()
    offload(attach(m1, ChunkPolicy(table), include=INCLUDE), tmp_path / "w")
    (tmp_path / "w" / "layers.0.self_attn.q_proj.dat").unlink()

    m2 = build()
    h2 = attach(m2, ChunkPolicy(table), include=INCLUDE)
    with pytest.raises(ValueError, match="missing or truncated"):
        offload(h2, tmp_path / "w")
    assert all(m.nc_flash is None for m in m2.modules() if isinstance(m, vlmflash.SparseLinear))
