"""Attach Neuron Chunking to any model built from ``nn.Linear`` layers.

Every projection the paper sparsifies (q/k/v/o/gate/up/down) performs the
same operation: given the input activation of an ``nn.Linear``, score each
input neuron by mean absolute activation, select which weight *rows* (input
dimensions) to use, and compute the projection with only those rows. That
makes ``nn.Linear`` the natural attachment point: no model-specific code and
no transformers fork.

Usage::

    import vlmflash

    handle = vlmflash.attach(
        model,
        include=r"layers\\.\\d+\\.(self_attn|mlp)\\.\\w+_proj$",
        policy=vlmflash.ChunkPolicy(vlmflash.LatencyTable.load("orin-agx")),
        sparsity=0.5,
    )
    with vlmflash.enabled():          # e.g. around multi-token frame forwards
        out = model(**batch)
    out = model(**batch)              # outside the context: exact dense compute
    handle.detach()                   # restore the original modules

Sparsification only happens inside :func:`enabled`; everywhere else the
wrapped module computes exactly like the original ``nn.Linear``.
"""

from __future__ import annotations

import json
import re
import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Protocol

import torch
from torch import nn

from .policy import Selection


_HOOK_DICTS = ("_forward_pre_hooks", "_forward_hooks", "_backward_hooks",
               "_state_dict_hooks", "_load_state_dict_pre_hooks")


def _move_hooks(src: nn.Module, dst: nn.Module) -> None:
    """Carry ordinary hooks across the module swap."""
    for attr in _HOOK_DICTS:
        registry = getattr(src, attr, None)
        if registry:
            getattr(dst, attr).update(registry)


def _validated_order(order: torch.Tensor, n: int, device, name: str) -> torch.Tensor:
    """A permutation of ``0..n-1`` on ``device``, or a ValueError naming it."""
    order = order.to(device=device, dtype=torch.long)
    if order.shape != (n,) or not torch.equal(
        torch.sort(order).values, torch.arange(n, device=order.device)
    ):
        raise ValueError(f"order must be a permutation of 0..{n - 1} for {name!r}")
    return order


class Policy(Protocol):
    """A neuron-selection policy: importance + budget + row size -> Selection."""

    def __call__(
        self, importance: torch.Tensor, num_load_rows: int, row_size_kb: float
    ) -> Selection: ...


@dataclass
class Record:
    """Per-projection statistics collected under ``enabled(collect=True)``."""

    module: str
    num_rows: int
    num_selected: int
    sum_values: float
    total_values: float
    est_cost_ms: float | None
    io_us: float | None = None  #: measured read time (flash mode only)


@dataclass
class _State:
    collect: bool = False
    records: list[Record] = field(default_factory=list)


_state: ContextVar[_State | None] = ContextVar("vlmflash_state", default=None)


@contextmanager
def enabled(collect: bool = False):
    """Turn sparsification on for the enclosed forward passes.

    The caller decides *when* sparsification applies. The paper enables it
    for multi-token frame forwards and stays dense for text tokens and
    decoding. With ``collect=True``, yields a list that fills with one
    :class:`Record` per attached projection call. A projection whose sparsity
    is 0 reports all of its rows.

    The switch is a ``ContextVar``: it applies to the current thread (and
    tasks it spawns), not to forwards running in other threads.
    """
    state = _State(collect=collect)
    token = _state.set(state)
    try:
        yield state.records
    finally:
        _state.reset(token)


class _FlashWeight:
    """Reads selected weight rows of one projection from its ``.dat`` file.

    The file is the layer's weight matrix stored *transposed* as a raw
    row-major blob: one file row = one input neuron = ``out_features *
    dtype_bytes`` contiguous bytes, so a chunk of neurons is one contiguous
    disk extent. Requires the native extension.
    """

    _warned_buffered = False

    def __init__(
        self,
        path: str,
        out_features: int,
        dtype: torch.dtype,
        num_threads: int = 8,
        max_read_kb: int = 768,
        try_direct: bool = True,
    ):
        self.path = str(path)
        self.out_features = out_features
        self.dtype = dtype
        self.row_bytes = out_features * dtype.itemsize
        self.num_threads = num_threads
        self.max_read_kb = max_read_kb
        self.try_direct = try_direct

    def read(self, mask: torch.Tensor, device) -> tuple[torch.Tensor, float]:
        """Rows selected by ``mask`` as a ``[k, out_features]`` tensor + io µs.

        The reader keeps one staging buffer per thread and reuses it, which
        avoids faulting in fresh pages on every read. A read onto a CUDA
        device returns a device copy and is unaffected, but a read onto the
        CPU returns a **view into that buffer**: the next CPU read on the same
        thread overwrites it. Clone the result if you need to keep it.
        """
        from ._native import native, unavailable_reason

        ext = native()
        if ext is None:
            raise RuntimeError(f"flash mode needs the native reader: {unavailable_reason()}")
        raw, io_us, _, direct = ext.read_rows(
            self.path,
            mask,
            self.row_bytes,
            str(device),
            self.num_threads,
            self.max_read_kb * 1024,
            self.try_direct,
        )
        if self.try_direct and not direct and not _FlashWeight._warned_buffered:
            _FlashWeight._warned_buffered = True
            warnings.warn(
                f"O_DIRECT is unavailable for {self.path}, so reads go through "
                "the page cache and the reported read times are not I/O times. "
                "Put the offload directory on a filesystem that supports it.",
                RuntimeWarning,
                stacklevel=2,
            )
        return raw.view(self.dtype), io_us


class SparseLinear(nn.Linear):
    """Drop-in ``nn.Linear`` that sparsifies its input rows when enabled.

    Created by :func:`attach`; shares the original layer's Parameter
    objects, so ``state_dict`` keys and values are unchanged. In *flash
    mode* (see :func:`vlmflash.offload`) the weight Parameter is dropped and
    rows are read from disk at every forward instead.
    """

    def __init__(self, *args, **kwargs):  # pragma: no cover - use from_linear
        super().__init__(*args, **kwargs)
        self._nc_init(None, None, 0.0, "")

    def _nc_init(self, policy, order, sparsity: float, name: str):
        self.nc_policy = policy
        self.nc_sparsity = float(sparsity)
        self.nc_name = name
        self.nc_flash: _FlashWeight | None = None
        self.nc_device = torch.device("cpu")
        if order is not None:
            self.register_buffer("nc_order", order, persistent=False)
        else:
            self.nc_order = None

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        policy: Policy,
        sparsity: float,
        name: str = "",
        order: torch.Tensor | None = None,
    ) -> "SparseLinear":
        if not 0.0 <= sparsity < 1.0:
            raise ValueError(f"sparsity must be in [0, 1), got {sparsity} for {name!r}")
        if getattr(linear, "_hf_hook", None) is not None:
            raise RuntimeError(
                f"{name or 'this module'} carries an accelerate hook, so it was "
                "loaded with device_map or CPU offload. Wrapping it would drop "
                "that hook. Load the model without device_map; flash mode is "
                "what replaces offloading here."
            )
        mod = cls.__new__(cls)
        nn.Module.__init__(mod)
        mod.in_features = linear.in_features
        mod.out_features = linear.out_features
        mod.weight = linear.weight
        mod.bias = linear.bias
        _move_hooks(linear, mod)
        if order is not None:
            order = _validated_order(
                order, linear.in_features, linear.weight.device, name
            )
            # Permute the weight columns once. The input is permuted to match
            # at forward time, so outputs are mathematically unchanged while
            # frequently-active neurons become contiguous on the row axis.
            with torch.no_grad():
                linear.weight.data = linear.weight.data[:, order]
        mod._nc_init(policy, order, sparsity, name)
        return mod

    @property
    def row_size_kb(self) -> float:
        """On-disk size of one input-neuron slice (one transposed row)."""
        if self.nc_flash is not None:
            return self.nc_flash.row_bytes / 1024
        return self.out_features * self.weight.element_size() / 1024

    def enable_flash(self, flash: _FlashWeight) -> None:
        """Drop the resident weight and read rows from ``flash`` at each forward.

        Used by :func:`vlmflash.offload`. The weight Parameter is removed
        from the module (it now lives on disk), so ``state_dict`` no longer
        contains it.
        """
        self.nc_device = self.weight.device
        self.nc_flash = flash
        self.register_parameter("weight", None)

    def _select(self, x: torch.Tensor, state: _State | None):
        """Importance -> policy -> Selection, or None for the dense path."""
        if state is None:
            return None
        if self.nc_sparsity <= 0.0:
            if state.collect:
                self._record_dense(x, state)
            return None
        importance = x.detach().abs().reshape(-1, self.in_features).mean(dim=0).float()
        num_skip = int(self.in_features * self.nc_sparsity)
        sel = self.nc_policy(importance, self.in_features - num_skip, self.row_size_kb)
        warned = getattr(self, "_nc_warned_empty", False)
        num_selected = sel.num_selected if (state.collect or not warned) else -1
        if not warned and num_selected == 0:
            self._nc_warned_empty = True
            warnings.warn(
                f"{self.nc_name}: selection is empty (budget smaller than the "
                f"smallest candidate window?); this projection degrades to its bias",
                RuntimeWarning,
                stacklevel=2,
            )
        if state.collect:
            state.records.append(
                Record(
                    module=self.nc_name,
                    num_rows=self.in_features,
                    num_selected=num_selected,
                    sum_values=sel.sum_values,
                    total_values=float(importance.sum()),
                    est_cost_ms=sel.est_cost_ms,
                )
            )
        return sel

    def _record_dense(self, x: torch.Tensor, state: _State) -> None:
        """Account for a projection that a layer-wise profile leaves dense."""
        total = float(x.detach().abs().reshape(-1, self.in_features).mean(dim=0).float().sum())
        table = getattr(self.nc_policy, "table", None)
        cost = table.read_ms(self.in_features * self.row_size_kb) if table is not None else None
        state.records.append(Record(self.nc_name, self.in_features, self.in_features,
                                    total, total, cost))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        state = _state.get()
        if self.nc_order is not None:
            x = x.index_select(-1, self.nc_order)
        sel = self._select(x, state)

        if self.nc_flash is None:
            if sel is None:
                return nn.functional.linear(x, self.weight, self.bias)
            return nn.functional.linear(x * sel.mask, self.weight, self.bias)

        # Flash mode: read the selected rows (all rows on the dense path).
        if sel is None:
            mask = torch.ones(self.in_features, dtype=torch.bool)
            x_sel = x
        else:
            mask = sel.mask
            x_sel = x[..., mask]
        w_rows, io_us = self.nc_flash.read(mask, x.device)
        if torch.is_grad_enabled() and w_rows.device.type == "cpu":
            # autograd would hold this view past the next read that moves it.
            w_rows = w_rows.clone()  # [k, out_features]
        if state is not None and state.collect:
            state.records[-1].io_us = io_us
        y = x_sel @ w_rows.to(x.dtype)
        if self.bias is not None:
            y = y + self.bias
        return y

    def _apply(self, fn, *args, **kwargs):
        """Keep track of the device across ``.to()``, ``.cuda()`` and friends.

        Flash mode drops the weight Parameter, so the base implementation has
        nothing left to move and nothing to read the new device back from.
        Put a scratch tensor through the same function to find out where the
        module now lives, which is where reads have to land.
        """
        out = super()._apply(fn, *args, **kwargs)
        if self.nc_flash is not None:
            self.nc_device = fn(torch.zeros(1, device=self.nc_device)).device
        return out

    def to_linear(self) -> nn.Linear:
        """Reconstruct a plain ``nn.Linear`` (undoing any column permutation).

        In flash mode the full weight is read back from disk.
        """
        linear = nn.Linear.__new__(nn.Linear)
        nn.Module.__init__(linear)
        linear.in_features = self.in_features
        linear.out_features = self.out_features
        if self.nc_flash is not None:
            full, _ = self.nc_flash.read(
                torch.ones(self.in_features, dtype=torch.bool), self.nc_device
            )
            # .t().contiguous() copies, which is what detaches this weight from
            # the reader's reusable staging buffer.
            linear.weight = nn.Parameter(full.t().contiguous(), requires_grad=False)
        else:
            linear.weight = self.weight
        linear.bias = self.bias
        _move_hooks(self, linear)
        if self.nc_order is not None:
            inverse = torch.empty_like(self.nc_order)
            inverse[self.nc_order] = torch.arange(
                self.nc_order.numel(), device=self.nc_order.device
            )
            with torch.no_grad():
                linear.weight.data = linear.weight.data[
                    :, inverse.to(linear.weight.device)
                ]
            # That assignment un-permuted the Parameter this module shares, so
            # give up the permutation too or we would keep permuting inputs
            # against a weight that no longer is.
            self.nc_order = None
        return linear

    def extra_repr(self) -> str:
        return (
            f"{super().extra_repr()}, sparsity={self.nc_sparsity}, "
            f"reordered={self.nc_order is not None}, flash={self.nc_flash is not None}"
        )


@dataclass
class AttachHandle:
    """Returned by :func:`attach`; knows how to undo the attachment."""

    model: nn.Module
    names: list[str]
    restore_callbacks: list[Callable[[], None]] = field(default_factory=list, repr=False)
    extra_io_us: float = field(default=0.0, repr=False)

    def read_io_us(self, records: Iterable[Record] = ()) -> float:
        """Measured flash-read time for ``records`` and the full backbone.

        Sparse projection weights report through :class:`Record`. Other
        language-model Parameters streamed by :func:`vlmflash.offload` report
        through this handle, so summing ``Record.io_us`` alone is incomplete
        when full-backbone offload is enabled.
        """
        return self.extra_io_us + sum(r.io_us or 0.0 for r in records)

    def detach(self) -> None:
        for restore in reversed(self.restore_callbacks):
            restore()
        self.restore_callbacks.clear()
        for name in self.names:
            parent = self.model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else self.model
            child = name.rsplit(".", 1)[-1]
            module = getattr(parent, child)
            if isinstance(module, SparseLinear):
                setattr(parent, child, module.to_linear())
        self.names.clear()


#: Matches the seven projections of Llama/Qwen-style decoder layers.
#:
#: Exclude vision-tower attention blocks, which otherwise match this pattern.
DEFAULT_INCLUDE = r"^(?!.*vision).*layers\.\d+\.(self_attn|mlp)\.\w+_proj$"

_PROJ_PARENT = {"q": "self_attn", "k": "self_attn", "v": "self_attn", "o": "self_attn",
                "gate": "mlp", "up": "mlp", "down": "mlp"}


def sparsity_map(
    per_layer: dict[int, dict[str, float]],
    template: str = "model.layers.{layer}.{parent}.{proj}_proj",
    names: Iterable[str] | None = None,
) -> dict[str, float]:
    """Expand ``{layer: {"q": 0.9, "down": 0.4, ...}}`` into module names.

    Use this to plug per-layer/per-projection sparsity levels from external
    profilers (e.g. TEAL, https://github.com/FasterDecoding/TEAL) into
    :func:`attach`.

    ``template`` fits a plain Llama or Qwen causal LM. A VLM keeps its language
    model a level further down, where the names read
    ``model.language_model.layers.0.self_attn.q_proj``. Pass
    ``names=handle.names`` and each entry is resolved against those by suffix
    instead of being formatted, which avoids guessing the layout.

    Note that TEAL's own ``effective_sparsity`` column is not the fraction of
    rows kept, so two masks picked at the same value there are not at the same
    row budget.
    """
    known = list(names) if names is not None else None
    out = {}
    for layer, projections in per_layer.items():
        for proj, sparsity in projections.items():
            if proj not in _PROJ_PARENT:
                raise ValueError(f"unknown projection {proj!r}; expected one of {sorted(_PROJ_PARENT)}")
            suffix = f"layers.{layer}.{_PROJ_PARENT[proj]}.{proj}_proj"
            if known is None:
                out[template.format(layer=layer, parent=_PROJ_PARENT[proj], proj=proj)] = sparsity
                continue
            hits = [n for n in known if n == suffix or n.endswith("." + suffix)]
            if len(hits) != 1:
                raise ValueError(
                    f"{'no' if not hits else 'more than one'} module name ends with "
                    f"{suffix!r}" + (f": {hits}" if hits else "")
                )
            out[hits[0]] = sparsity
    return out


def layerwise_sparsity(path: str | Path, level: float) -> Callable[[str], float]:
    """Layer-wise sparsity for :func:`attach` from a profile in ``configs/``.

    The paper does not prune every projection equally. TEAL profiling decides
    how one overall ``level`` is spread over layers and projections, and
    ``configs/teal-*.json`` holds the result for the paper's models::

        attach(model, policy, sparsity=layerwise_sparsity("configs/teal-....json", 0.4))
    """
    doc = json.loads(Path(path).read_text())
    if level == 0:
        return lambda name: 0.0
    levels = {float(k): v for k, v in doc["levels"].items()}
    if round(level, 4) not in levels:
        raise ValueError(f"{path} has no level {level}; available: {sorted(levels)}")
    per_layer, projections = levels[round(level, 4)], doc["projections"]

    def sparsity(name: str) -> float:
        hit = re.search(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)_proj$", name)
        if hit is None or int(hit[1]) >= len(per_layer) or hit[2] not in projections:
            raise ValueError(f"{path} has no entry for {name!r}; is it for another model?")
        return per_layer[int(hit[1])][projections.index(hit[2])]
    sparsity.num_layers = len(per_layer)
    return sparsity


def attach(
    model: nn.Module,
    policy: Policy,
    include: str = DEFAULT_INCLUDE,
    sparsity: float | dict[str, float] | Callable[[str], float] = 0.5,
    orders: dict[str, torch.Tensor] | None = None,
) -> AttachHandle:
    """Replace matching ``nn.Linear`` modules with :class:`SparseLinear`.

    Args:
        model: any PyTorch model.
        policy: neuron-selection policy, e.g. :class:`~vlmflash.ChunkPolicy`.
        include: regex matched with ``re.search`` against qualified module
            names. Only ``nn.Linear`` matches are wrapped.
        sparsity: either one ratio for all modules, a ``{module_name:
            ratio}`` mapping with one entry for every module selected by
            ``include``, or a callable ``name -> ratio``. Ratio 0 disables
            sparsification for that module.
        orders: optional ``{module_name: permutation}`` from hot-cold
            reordering (see :mod:`vlmflash.reorder`). Weight columns are
            permuted **in place** (shared with ``state_dict``) until
            ``detach()`` restores the original layout, so do not
            save a checkpoint while attached with orders.

    Returns:
        An :class:`AttachHandle`; call ``.detach()`` to restore the model.
    """
    pattern = re.compile(include)
    targets = [
        (name, module)
        for name, module in model.named_modules()
        if pattern.search(name) and type(module) is nn.Linear
    ]
    if not targets:
        raise ValueError(f"no nn.Linear module matches include pattern {include!r}")

    def resolve_sparsity(name: str) -> float:
        if callable(sparsity):
            return sparsity(name)
        if isinstance(sparsity, dict):
            return sparsity.get(name, 0.0)
        return sparsity

    profiled = getattr(sparsity, "num_layers", None)
    if profiled is not None:
        attached = {hit[1] for name, _ in targets if (hit := re.search(r"layers\.(\d+)\.", name))}
        if len(attached) != profiled:
            warnings.warn(f"the sparsity profile covers {profiled} layers but {len(attached)} "
                          "are attached; is it for another model?", stacklevel=2)

    if isinstance(sparsity, dict):
        matched = {name for name, _ in targets}
        supplied = set(sparsity)
        absent = sorted(matched - supplied)
        unexpected = sorted(supplied - matched)
        if absent or unexpected:
            details = []
            if absent:
                details.append(f"missing {len(absent)} included modules, e.g. {absent[:3]}")
            if unexpected:
                details.append(f"has {len(unexpected)} names outside include, e.g. {unexpected[:3]}")
            raise ValueError(
                "sparsity mapping must exactly cover the modules selected by "
                f"include ({'; '.join(details)})"
            )

    # Validate everything first: from_linear permutes weight columns in place,
    # so a failure part-way through the loop would leave the model modified with
    # no handle to undo it.
    plan = []
    for name, module in targets:
        sparsity_value = resolve_sparsity(name)
        if not 0.0 <= sparsity_value < 1.0:
            raise ValueError(
                f"sparsity must be in [0, 1), got {sparsity_value} for {name!r}"
            )
        order = orders.get(name) if orders else None
        if order is not None:
            order = _validated_order(
                order, module.in_features, module.weight.device, name
            )
        plan.append((name, module, sparsity_value, order))

    names = []
    for name, module, sparsity_value, order in plan:
        wrapped = SparseLinear.from_linear(
            module, policy, sparsity_value, name=name, order=order
        )
        parent = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
        setattr(parent, name.rsplit(".", 1)[-1], wrapped)
        names.append(name)
    return AttachHandle(model, names)
