"""Flash offloading: dump attached weights to disk, then read rows on demand.

:func:`offload` converts every module attached by :func:`vlmflash.attach`
into *flash mode*: the weight matrix is written **transposed** as a raw
row-major ``.dat`` blob (one file row = one input neuron = one contiguous
disk extent, which is what makes chunked reads contiguous), the resident
weight Parameter is dropped, and each forward reads only the selected rows
via the native O_DIRECT reader.

Usage::

    handle = vlmflash.attach(model, policy, ...)
    vlmflash.offload(handle, "offloaded/my-model")
    with vlmflash.enabled():
        out = model(**batch)          # weights stream from flash

Passing the same directory again reuses what is already there: ``meta.json``
records each module's shape, dtype and a content fingerprint, and a dump that
does not match is refused rather than silently reused.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import torch
from torch import nn

from .linear import AttachHandle, SparseLinear, _FlashWeight

_META = "meta.json"

_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}

# The paper keeps the vision side resident. LLaVA-style checkpoints place the
# multimodal projector and image separator outside module names containing
# "vision", so that word alone is not a sufficient boundary. The LM head stays
# in memory as well (Appendix L).
_RESIDENT_NAMES = ("vision", "multi_modal_projector", "mm_projector", "image_newline", "lm_head")


def _is_resident_parameter(module_name: str, parameter_name: str) -> bool:
    name = f"{module_name}.{parameter_name}".lower()
    return any(part in name for part in _RESIDENT_NAMES)


class _FlashParameters:
    """Temporarily materialize a module's non-sparse Parameters for forward.

    They live on flash between module calls. This covers embeddings, norms
    and non-sparsified projections, while :class:`SparseLinear`
    continues to read only its selected weight rows.
    """

    def __init__(self, module: nn.Module, entries: dict[str, dict], directory: Path,
                 num_threads: int, max_read_kb: int, try_direct: bool, on_read):
        self.module = module
        self.on_read = on_read
        self.entries = entries
        self.values: dict[str, tuple[_FlashWeight, tuple[int, ...], torch.device, bool]] = {}
        for name, entry in entries.items():
            shape = tuple(entry["shape"])
            rows = shape[0] if shape else 1
            columns = int(torch.tensor(shape).prod()) // rows if shape else 1
            self.values[name] = (
                _FlashWeight(directory / f"{entry['file']}.dat", columns,
                             _DTYPES[entry["dtype"]], num_threads, max_read_kb, try_direct),
                shape,
                torch.device(entry["device"]),
                entry["requires_grad"],
            )
        self.pre_handle = module.register_forward_pre_hook(self._pre)
        self.post_handle = module.register_forward_hook(self._post)

    def _load(self, name: str) -> nn.Parameter:
        flash, shape, device, requires_grad = self.values[name]
        rows = shape[0] if shape else 1
        raw, io_us = flash.read(torch.ones(rows, dtype=torch.bool), device)
        self.on_read(io_us)
        # CPU reads are views into the native reader's reusable staging buffer.
        # A module can have several Parameters, so retain each before loading
        # the next one.
        return nn.Parameter(raw.reshape(shape).clone(), requires_grad=requires_grad)

    def _pre(self, module: nn.Module, _args) -> None:
        for name in self.values:
            if module._parameters.get(name) is None:
                module.register_parameter(name, self._load(name))

    def _post(self, module: nn.Module, _args, output):
        for name in self.values:
            module.register_parameter(name, None)
        return output

    def restore(self) -> None:
        self.pre_handle.remove()
        self.post_handle.remove()
        for name in self.values:
            self.module.register_parameter(name, self._load(name))


def _dtype_name(dtype: torch.dtype) -> str:
    name = str(dtype).removeprefix("torch.")
    if name not in _DTYPES:
        raise ValueError(f"unsupported flash dtype {name!r}; use one of {sorted(_DTYPES)}")
    return name


def offload(
    handle: AttachHandle,
    directory: str | Path,
    *,
    num_threads: int = 8,
    max_read_kb: int = 768,
    try_direct: bool = True,
    full_backbone: bool = True,
) -> None:
    """Write attached weights to ``directory`` and switch modules to flash mode.

    If ``directory`` already holds a dump for these modules (matching
    ``meta.json``), the existing files are reused and nothing is rewritten.
    The weights are only dropped from memory. By default every language-backbone
    Parameter outside sparse projection weights is also streamed for its
    module's forward. This makes the language-model backbone flash-resident.
    The vision encoder, the LM head and the runtime KV cache stay resident. Set
    ``full_backbone=False`` for the former projection-only behavior.
    """
    if not handle.names:
        raise ValueError("handle has no attached modules (already detached?)")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    meta_path = directory / _META
    existing = json.loads(meta_path.read_text()) if meta_path.exists() else None

    meta: dict[str, dict] = {}
    modules: list[tuple[str, SparseLinear]] = []
    for name in handle.names:
        module = handle.model.get_submodule(name)
        if not isinstance(module, SparseLinear):
            raise TypeError(f"{name} is not a SparseLinear; was the handle detached?")
        if module.nc_flash is not None:
            raise RuntimeError(f"{name} is already in flash mode")
        w = module.weight.detach()
        sample = w.flatten()[:2048].to(torch.float32).cpu()
        entry = {
            "kind": "sparse_linear",
            "in_features": module.in_features,
            "out_features": module.out_features,
            "dtype": _dtype_name(module.weight.dtype),
            # Content fingerprint so a stale dump for different weights is
            # rejected instead of silently reused.
            "fingerprint": hashlib.sha256(sample.numpy().tobytes()).hexdigest()[:16],
        }
        meta[name] = entry
        modules.append((name, module))

    parameter_groups: list[tuple[nn.Module, dict[str, dict]]] = []
    if full_backbone:
        # A tied embedding is the LM head's own tensor, so it is in memory already.
        resident = {id(parameter) for module_name, module in handle.model.named_modules()
                    for parameter_name, parameter in module.named_parameters(recurse=False)
                    if _is_resident_parameter(module_name, parameter_name)}
        for module_name, module in handle.model.named_modules():
            entries: dict[str, dict] = {}
            for parameter_name, parameter in list(module.named_parameters(recurse=False)):
                if isinstance(module, SparseLinear) and parameter_name == "weight":
                    continue
                if id(parameter) in resident:
                    continue
                key = f"{module_name}.__param__.{parameter_name}" if module_name else parameter_name
                sample = parameter.detach().flatten()[:2048].to(torch.float32).cpu()
                filename = key.replace("/", "_")
                entries[parameter_name] = {
                    "kind": "parameter",
                    "shape": list(parameter.shape),
                    "dtype": _dtype_name(parameter.dtype),
                    "device": str(parameter.device),
                    "requires_grad": parameter.requires_grad,
                    "fingerprint": hashlib.sha256(sample.numpy().tobytes()).hexdigest()[:16],
                    "file": filename,
                }
                meta[key] = entries[parameter_name]
            if entries:
                parameter_groups.append((module, entries))

    if existing is not None:
        mismatch = {k for k in set(meta) | set(existing) if existing.get(k) != meta.get(k)}
        if mismatch:
            raise ValueError(
                f"{directory} holds an incompatible dump (mismatched modules: "
                f"{sorted(mismatch)[:3]}...); use a fresh directory"
            )
        # Weights are about to be dropped from memory, so make sure every file
        # is actually there rather than failing at the first forward.
        for name, entry in meta.items():
            dat = directory / f"{entry.get('file', name)}.dat"
            if entry["kind"] == "sparse_linear":
                want = entry["in_features"] * entry["out_features"] * _DTYPES[entry["dtype"]].itemsize
            else:
                want = int(torch.tensor(entry["shape"]).prod()) * _DTYPES[entry["dtype"]].itemsize
            if not dat.exists() or dat.stat().st_size != want:
                raise ValueError(
                    f"{dat} is missing or truncated; delete {directory} and "
                    f"offload again"
                )
    else:
        for name, module in modules:
            # Transposed, contiguous: file row = input neuron.
            wt = module.weight.detach().t().contiguous().cpu()
            dat = directory / f"{name}.dat"
            with open(dat, "wb") as f:
                f.write(wt.view(torch.uint8).numpy().tobytes())
                f.flush()
                # The first forward reads this back with O_DIRECT, which would
                # otherwise wait on writeback and report it as read time.
                os.fsync(f.fileno())
        for module, entries in parameter_groups:
            for parameter_name, entry in entries.items():
                parameter = module._parameters[parameter_name].detach().contiguous().cpu()
                with open(directory / f"{entry['file']}.dat", "wb") as f:
                    f.write(parameter.view(torch.uint8).numpy().tobytes())
                    f.flush()
                    os.fsync(f.fileno())
        meta_path.write_text(json.dumps(meta, indent=1))

    for name, module in modules:
        module.enable_flash(
            _FlashWeight(
                directory / f"{name}.dat",
                module.out_features,
                module.weight.dtype,
                num_threads=num_threads,
                max_read_kb=max_read_kb,
                try_direct=try_direct,
            )
        )
    for module, entries in parameter_groups:
        group = _FlashParameters(
            module, entries, directory, num_threads, max_read_kb, try_direct,
            lambda io_us: setattr(handle, "extra_io_us", handle.extra_io_us + io_us),
        )
        for parameter_name in entries:
            module.register_parameter(parameter_name, None)
        handle.restore_callbacks.append(group.restore)
