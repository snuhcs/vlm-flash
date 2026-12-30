"""Hot-cold offline neuron reordering (paper Sec. 3.3).

Neurons are counted as *active* whenever they fall in the top-``(1 -
sparsity)`` share of a projection input's importance scores, over a small
calibration run. Sorting neurons by activation frequency (hottest first)
clusters frequently-loaded weight rows together on disk, which improves
access contiguity on top of what runtime chunk selection achieves.

Usage::

    profiler = FrequencyProfiler(model, include=vlmflash.DEFAULT_INCLUDE)
    with profiler:
        for batch in calibration_data:
            model(**batch)
    orders = profiler.orders()                    # {module_name: permutation}
    save_orders(orders, "profiles/my-model/orders")

    handle = vlmflash.attach(model, policy, orders=orders, ...)

The permutation is applied to the weight columns at attach time and to the
activation at forward time, so model outputs are mathematically unchanged.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch
from torch import nn


class FrequencyProfiler:
    """Counts per-neuron activation frequency on the inputs of target Linears.

    A context manager: hooks are installed on ``__enter__`` and removed on
    ``__exit__``. Run any number of calibration forwards inside the block.
    """

    def __init__(self, model: nn.Module, include: str, sparsity: float = 0.5):
        if not 0.0 < sparsity < 1.0:
            raise ValueError(f"sparsity must be in (0, 1), got {sparsity}")
        pattern = re.compile(include)
        self._targets = {
            name: module
            for name, module in model.named_modules()
            if pattern.search(name) and type(module) is nn.Linear
        }
        if not self._targets:
            raise ValueError(f"no nn.Linear module matches include pattern {include!r}")
        self.sparsity = sparsity
        self.counts: dict[str, torch.Tensor] = {}
        self.num_samples = 0
        self._handles: list = []

    def _hook(self, name: str):
        def fn(module: nn.Linear, args):
            (x,) = args
            importance = x.detach().abs().reshape(-1, module.in_features).mean(dim=0)
            k = module.in_features - int(module.in_features * self.sparsity)
            active = torch.zeros_like(importance, dtype=torch.int64)
            active[torch.topk(importance, k).indices] = 1
            counts = self.counts.setdefault(
                name, torch.zeros(module.in_features, dtype=torch.int64)
            )
            counts += active.cpu()
            if name == next(iter(self._targets)):
                self.num_samples += 1

        return fn

    def __enter__(self) -> "FrequencyProfiler":
        for name, module in self._targets.items():
            self._handles.append(module.register_forward_pre_hook(self._hook(name)))
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def orders(self) -> dict[str, torch.Tensor]:
        """Per-module permutations, hottest (most frequently active) first."""
        if not self.counts:
            raise RuntimeError("no calibration forwards were observed")
        return {
            name: torch.argsort(counts, descending=True, stable=True)
            for name, counts in self.counts.items()
        }


def save_orders(orders: dict[str, torch.Tensor], directory: str | Path) -> None:
    """Write one ``<module_name>.pt`` per permutation into ``directory``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, order in orders.items():
        torch.save(order, directory / f"{name}.pt")


def load_orders(directory: str | Path) -> dict[str, torch.Tensor]:
    """Orders from :func:`save_orders`, or from the ``.npz`` of ``scripts/reorder.py``."""
    directory = Path(directory)
    if directory.suffix == ".npz":
        with np.load(directory) as z:
            return {k: torch.from_numpy(z[k]) for k in z.files}
    orders = {
        p.name[: -len(".pt")]: torch.load(p, weights_only=True)
        for p in sorted(directory.glob("*.pt"))
    }
    if not orders:
        raise FileNotFoundError(f"no *.pt permutation files under {directory}")
    return orders
