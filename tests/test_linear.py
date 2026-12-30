import re

import numpy as np
import pytest
import torch
from torch import nn

import vlmflash
from vlmflash import ChunkPolicy, FrequencyProfiler, LatencyTable, TopKPolicy, attach, enabled


class DecoderLayer(nn.Module):
    def __init__(self, hidden=64, inter=128):
        super().__init__()
        self.self_attn = nn.ModuleDict(
            {f"{p}_proj": nn.Linear(hidden, hidden, bias=False) for p in "qkvo"}
        )
        self.mlp = nn.ModuleDict(
            {
                "gate_proj": nn.Linear(hidden, inter, bias=False),
                "up_proj": nn.Linear(hidden, inter, bias=False),
                "down_proj": nn.Linear(inter, hidden, bias=False),
            }
        )

    def forward(self, x):
        a = self.self_attn["o_proj"](
            self.self_attn["q_proj"](x)
            * self.self_attn["k_proj"](x).sigmoid()
            * self.self_attn["v_proj"](x).sigmoid()
        )
        h = x + a
        m = self.mlp["down_proj"](
            self.mlp["gate_proj"](h).sigmoid() * self.mlp["up_proj"](h)
        )
        return h + m


class TinyModel(nn.Module):
    def __init__(self, num_layers=2):
        super().__init__()
        self.layers = nn.ModuleList(DecoderLayer() for _ in range(num_layers))
        self.head = nn.Linear(64, 16)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.head(x)


INCLUDE = r"layers\.\d+\.(self_attn|mlp)\.\w+_proj$"


@pytest.fixture
def table():
    return LatencyTable.bundled("orin-agx")


@pytest.fixture
def model():
    torch.manual_seed(0)
    return TinyModel().eval()


@pytest.fixture
def x():
    return torch.randn(1, 10, 64, generator=torch.Generator().manual_seed(1))


def test_attach_targets_only_included_linears(model, table):
    handle = attach(model, ChunkPolicy(table), include=INCLUDE)
    assert len(handle.names) == 2 * 7  # 2 layers x 7 projections
    assert not isinstance(model.head, vlmflash.SparseLinear)  # head untouched


@pytest.mark.parametrize(
    "name, wrapped",
    [
        # A plain causal LM, and a VLM whose language model sits one level down.
        ("model.layers.3.self_attn.q_proj", True),
        ("model.layers.3.mlp.down_proj", True),
        ("model.language_model.layers.3.self_attn.o_proj", True),
        # A SigLIP or CLIP tower names its blocks the same way, but the paper
        # sparsifies the language model only.
        ("model.vision_tower.vision_model.encoder.layers.3.self_attn.q_proj", False),
        ("vision_model.encoder.layers.0.self_attn.out_proj", False),
    ],
)
def test_default_include_covers_the_language_model_only(name, wrapped):
    assert bool(re.search(vlmflash.DEFAULT_INCLUDE, name)) is wrapped


def test_disabled_is_bitwise_identical(model, x, table):
    ref = model(x)
    attach(model, ChunkPolicy(table), include=INCLUDE, sparsity=0.5)
    assert torch.equal(model(x), ref)  # outside enabled(): exact dense compute


def test_state_dict_unchanged(model, table):
    keys_before = set(model.state_dict().keys())
    values_before = {k: v.clone() for k, v in model.state_dict().items()}
    attach(model, ChunkPolicy(table), include=INCLUDE)
    assert set(model.state_dict().keys()) == keys_before
    for k, v in model.state_dict().items():
        assert torch.equal(v, values_before[k])


def test_enabled_sparsifies_and_collects(model, x, table):
    ref = model(x)
    attach(model, ChunkPolicy(table), include=INCLUDE, sparsity=0.5)
    with enabled(collect=True) as records:
        out = model(x)
    assert not torch.equal(out, ref)  # sparsified compute differs
    assert len(records) == 2 * 7
    for r in records:
        assert 0 < r.num_selected <= r.num_rows - int(r.num_rows * 0.5)
        assert r.sum_values <= r.total_values + 1e-6
    # After the context, dense again.
    assert torch.equal(model(x), ref)


def test_zero_sparsity_is_dense_even_when_enabled(model, x, table):
    ref = model(x)
    attach(model, ChunkPolicy(table), include=INCLUDE, sparsity=0.0)
    with enabled():
        assert torch.equal(model(x), ref)


def test_per_module_sparsity_dict(model, x, table):
    ref = model(x)
    only = "layers.0.mlp.down_proj"
    levels = {
        name: 0.9 if name == only else 0.0
        for name, module in model.named_modules()
        if re.search(INCLUDE, name) and type(module) is nn.Linear
    }
    attach(model, TopKPolicy(), include=INCLUDE, sparsity=levels)
    with enabled(collect=True) as records:
        out = model(x)
    sparsified = [r for r in records if r.num_selected < r.num_rows]
    assert [r.module for r in sparsified] == [only]
    assert not torch.equal(out, ref)


def test_load_orders_reads_the_calibration_script_output(tmp_path):
    order = torch.randperm(8)
    np.savez_compressed(tmp_path / "orders.npz", **{"layers.0.mlp.up_proj": order.numpy()})
    got = vlmflash.load_orders(tmp_path / "orders.npz")
    assert list(got) == ["layers.0.mlp.up_proj"]
    assert torch.equal(got["layers.0.mlp.up_proj"], order)


def test_detach_restores_exactly(model, x, table):
    ref = model(x)
    classes_before = {n: type(m) for n, m in model.named_modules()}
    handle = attach(model, ChunkPolicy(table), include=INCLUDE)
    handle.detach()
    assert {n: type(m) for n, m in model.named_modules()} == classes_before
    assert torch.equal(model(x), ref)


def test_reorder_preserves_outputs(model, x, table):
    """Random permutations (stand-in for hot-cold orders) must not change
    outputs, since weight columns and activations are permuted consistently."""
    ref = model(x)
    g = torch.Generator().manual_seed(3)
    orders = {
        name: torch.randperm(module.in_features, generator=g)
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and "proj" in name
    }
    handle = attach(model, ChunkPolicy(table), include=INCLUDE, orders=orders)
    assert torch.allclose(model(x), ref, atol=1e-5)  # dense path, permuted layout
    handle.detach()
    assert torch.allclose(model(x), ref, atol=1e-5)  # permutation undone


def test_frequency_profiler_and_orders_roundtrip(model, x, table, tmp_path):
    with FrequencyProfiler(model, include=INCLUDE, sparsity=0.5) as prof:
        model(x)
        model(x + 1)
    orders = prof.orders()
    assert len(orders) == 2 * 7
    for name, order in orders.items():
        n = order.numel()
        assert torch.equal(torch.sort(order).values, torch.arange(n))  # permutation
        # Hottest first: counts along the order must be non-increasing.
        counts = prof.counts[name][order]
        assert (counts[:-1] >= counts[1:]).all()

    vlmflash.save_orders(orders, tmp_path / "orders")
    loaded = vlmflash.load_orders(tmp_path / "orders")
    assert set(loaded) == set(orders)
    for name in orders:
        assert torch.equal(loaded[name], orders[name])

    # Full loop: profile -> attach with orders -> outputs preserved.
    ref = model(x)
    attach(model, ChunkPolicy(table), include=INCLUDE, orders=orders)
    assert torch.allclose(model(x), ref, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_reorder_on_cuda_model(model, x, table):
    """CPU permutations must follow the model onto its device."""
    model = model.cuda()
    x = x.cuda()
    ref = model(x)
    orders = {
        name: torch.randperm(m.in_features)  # deliberately CPU
        for name, m in model.named_modules()
        if isinstance(m, nn.Linear) and "proj" in name
    }
    attach(model, ChunkPolicy(table), include=INCLUDE, orders=orders)
    assert torch.allclose(model(x), ref, atol=1e-2)


def test_attach_rejects_unmatched_pattern(model, table):
    with pytest.raises(ValueError, match="no nn.Linear"):
        attach(model, ChunkPolicy(table), include=r"does_not_exist")


def test_attach_rejects_bad_sparsity(model, table):
    with pytest.raises(ValueError, match="sparsity"):
        attach(model, ChunkPolicy(table), include=INCLUDE, sparsity=1.0)


def test_sparsity_map_expands_layer_projections():
    m = vlmflash.sparsity_map({0: {"q": 0.9, "down": 0.4}, 2: {"gate": 0.3}})
    assert m == {
        "model.layers.0.self_attn.q_proj": 0.9,
        "model.layers.0.mlp.down_proj": 0.4,
        "model.layers.2.mlp.gate_proj": 0.3,
    }
    with pytest.raises(ValueError, match="unknown projection"):
        vlmflash.sparsity_map({0: {"qq": 0.5}})


def test_sparsity_map_resolves_against_real_names():
    """A VLM keeps its language model a level down, so the default template
    misses. Resolving against the attached names avoids guessing the layout."""
    names = [
        "model.language_model.layers.1.self_attn.q_proj",
        "model.language_model.layers.11.self_attn.q_proj",
        "model.language_model.layers.1.mlp.down_proj",
    ]
    m = vlmflash.sparsity_map({1: {"q": 0.9, "down": 0.4}}, names=names)
    assert m == {
        "model.language_model.layers.1.self_attn.q_proj": 0.9,
        "model.language_model.layers.1.mlp.down_proj": 0.4,
    }  # layer 1 must not pick up layer 11
    with pytest.raises(ValueError, match="no module name ends with"):
        vlmflash.sparsity_map({99: {"q": 0.5}}, names=names)


def test_sparsity_dict_requires_every_included_module(model, table):
    with pytest.raises(ValueError, match="missing .*included modules"):
        attach(model, ChunkPolicy(table), include=INCLUDE,
               sparsity={"layers.0.mlp.down_proj": 0.5})


def test_sparsity_dict_rejects_names_outside_include(model, table):
    with pytest.raises(ValueError, match="outside include"):
        attach(model, ChunkPolicy(table), include=INCLUDE, sparsity={"typo.name": 0.5})


def test_attach_rejects_non_permutation_order(model, table):
    orders = {"layers.0.self_attn.q_proj": torch.zeros(64, dtype=torch.long)}  # not a permutation
    with pytest.raises(ValueError, match="permutation"):
        attach(model, ChunkPolicy(table), include=INCLUDE, orders=orders)


def test_attach_failure_leaves_model_untouched(model, x, table):
    """A bad order for a later module must not leave earlier ones permuted."""
    ref = model(x)
    before = {n: type(m) for n, m in model.named_modules()}
    orders = {
        name: torch.randperm(m.in_features)
        for name, m in model.named_modules()
        if isinstance(m, nn.Linear) and "proj" in name
    }
    orders["layers.1.mlp.down_proj"] = torch.zeros(128, dtype=torch.long)  # invalid
    with pytest.raises(ValueError, match="permutation"):
        attach(model, ChunkPolicy(table), include=INCLUDE, orders=orders)
    assert {n: type(m) for n, m in model.named_modules()} == before
    assert torch.equal(model(x), ref)  # no weight was permuted in place


def test_attach_failure_on_bad_sparsity_leaves_model_untouched(model, x, table):
    ref = model(x)
    levels = {
        name: 0.5
        for name, module in model.named_modules()
        if re.search(INCLUDE, name) and type(module) is nn.Linear
    }
    levels["layers.1.mlp.up_proj"] = 1.5
    with pytest.raises(ValueError, match="sparsity"):
        attach(model, ChunkPolicy(table), include=INCLUDE, sparsity=levels)
    assert torch.equal(model(x), ref)
    assert not any(isinstance(m, vlmflash.SparseLinear) for m in model.modules())


def test_to_linear_does_not_disturb_the_attached_module(model, x, table):
    """to_linear() hands the permutation back through a shared Parameter, so a
    caller that discards the result, or calls it twice, must not be punished."""
    ref = model(x)
    g = torch.Generator().manual_seed(5)
    orders = {
        name: torch.randperm(m.in_features, generator=g)
        for name, m in model.named_modules()
        if isinstance(m, nn.Linear) and "proj" in name
    }
    handle = attach(model, ChunkPolicy(table), include=INCLUDE, orders=orders)
    target = model.get_submodule("layers.0.mlp.down_proj")

    plain = target.to_linear()
    assert type(plain) is nn.Linear
    assert torch.allclose(model(x), ref, atol=1e-5)  # discarding it changed nothing
    target.to_linear()                               # and it does not invert twice
    assert torch.allclose(model(x), ref, atol=1e-5)
    handle.detach()
    assert torch.allclose(model(x), ref, atol=1e-5)


def test_sparsity_dict_rejects_mixed_missing_and_unmatched_keys(model, table):
    with pytest.raises(ValueError, match="missing .*outside include"):
        attach(model, TopKPolicy(), include=INCLUDE,
               sparsity={"layers.0.mlp.down_proj": 0.5,
                         "model.layers.0.mlp.down_proj": 0.5})
