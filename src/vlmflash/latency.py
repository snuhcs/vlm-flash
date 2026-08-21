"""Chunk-based flash-read latency model (paper Sec. 3.1).

A :class:`LatencyTable` maps a contiguous-chunk size (KB) to its profiled
read latency (ms). The total latency of an arbitrary access pattern is
estimated as the sum of per-chunk latencies over its contiguity
distribution. Tables are profiled once per (device, flash) pair and stored
as JSON. The tables measured for the paper (Jetson Orin AGX / Nano) ship
with the package. See :func:`bundled_profiles`.
"""

from __future__ import annotations

import bisect
import importlib.resources
import json
import math
from pathlib import Path

import torch

_FORMAT = "vlmflash-latency-table-v1"


def bundled_profiles() -> tuple[str, ...]:
    """Names of the latency profiles that ship with the package."""
    root = importlib.resources.files("vlmflash") / "profiles"
    return tuple(sorted(p.name[: -len(".json")] for p in root.iterdir() if p.name.endswith(".json")))


class LatencyTable:
    """Lookup table T[s]: read latency (ms) of one contiguous chunk of s KB."""

    def __init__(self, kb_to_ms: dict[int | str, float], meta: dict | None = None):
        if not kb_to_ms:
            raise ValueError("latency table must not be empty")
        table: dict[int, float] = {}
        for k, v in kb_to_ms.items():
            key, val = int(k), float(v)
            if key < 1:
                raise ValueError(f"chunk-size keys must be >= 1 KB, got {k!r}")
            if not math.isfinite(val) or val <= 0:
                raise ValueError(f"latency for {key} KB must be a positive finite number, got {v!r}")
            table[key] = val
        self._table = table
        self._keys = sorted(table)
        self.meta = meta or {}

    @classmethod
    def from_json(cls, path: str | Path) -> "LatencyTable":
        with open(path) as f:
            doc = json.load(f)
        if doc.get("format") != _FORMAT:
            raise ValueError(f"{path}: expected format {_FORMAT!r}, got {doc.get('format')!r}")
        meta = {k: v for k, v in doc.items() if k not in ("table", "format", "unit")}
        return cls(doc["table"], meta=meta)

    @classmethod
    def load(cls, name_or_path: str | Path) -> "LatencyTable":
        """Load a bundled profile by name, or a table from a JSON path."""
        if Path(name_or_path).exists():
            return cls.from_json(name_or_path)
        return cls.bundled(str(name_or_path))

    @classmethod
    def bundled(cls, name: str) -> "LatencyTable":
        """Load a profile that ships with the package, e.g. ``"orin-agx"``."""
        available = bundled_profiles()
        if name not in available:
            raise ValueError(f"unknown bundled profile {name!r}; available: {available}")
        ref = importlib.resources.files("vlmflash") / "profiles" / f"{name}.json"
        with importlib.resources.as_file(ref) as path:
            return cls.from_json(path)

    def as_dict(self) -> dict[int, float]:
        """Copy of the underlying {chunk_size_kb: latency_ms} mapping."""
        return dict(self._table)

    @property
    def max_kb(self) -> int:
        """Largest profiled chunk size (KB), the throughput-saturation point."""
        return self._keys[-1]

    def chunk_ms(self, chunk_kb: float) -> float:
        """Latency of reading one contiguous chunk of ``chunk_kb`` kilobytes.

        Exact table hit when ``chunk_kb`` is a profiled size, otherwise linear
        interpolation between the two neighbouring sizes. Outside the profiled
        range the nearest end is scaled by the size ratio.

        Interpolating between neighbours rather than scaling one of them
        matters on a table profiled with a step larger than 1 KB: T[s] is
        overhead-dominated at small s, so scaling T[1] to 4 KB overprices a
        4 KB read several-fold.
        """
        if chunk_kb <= 0:
            raise ValueError(f"chunk_kb must be positive, got {chunk_kb}")
        key = int(chunk_kb)
        if key == chunk_kb and key in self._table:
            return self._table[key]
        i = bisect.bisect_left(self._keys, chunk_kb)
        if i == 0 or i == len(self._keys):
            end = self._keys[0 if i == 0 else -1]
            return self._table[end] * (chunk_kb / end)
        lo, hi = self._keys[i - 1], self._keys[i]
        w = (chunk_kb - lo) / (hi - lo)
        return self._table[lo] * (1 - w) + self._table[hi] * w

    def read_ms(self, kb: float) -> float:
        """Cost of one contiguous read of ``kb`` KB.

        Same as :meth:`chunk_ms` but floored at the smallest profiled size, so
        a sub-block read is not priced below what the device can actually do.
        Selection and estimation both go through this, so they always agree.
        """
        return self.chunk_ms(max(float(self._keys[0]), kb))

    def mask_elat_ms(self, mask: torch.Tensor, row_size_kb: float) -> float:
        """Estimated latency (ms) of loading the rows selected by ``mask``.

        ``mask`` is a boolean tensor over weight rows (flattened if
        multi-dimensional, with non-bool tensors read as nonzero =
        selected). ``row_size_kb`` is the on-disk size of one row. The mask
        is decomposed into maximal contiguous runs, where adjacent selected
        rows merge into one chunk, and per-chunk latencies are summed. This is
        the canonical way to compare the read cost of two masks.
        """
        total = 0.0
        for run_rows, count in self.contiguity_histogram(mask).items():
            total += self.read_ms(run_rows * row_size_kb) * count
        return total

    @staticmethod
    def contiguity_histogram(mask: torch.Tensor) -> dict[int, int]:
        """Run-length histogram of a row mask: {run_length_rows: count}.

        Nonzero entries count as selected. Multi-dimensional masks are
        flattened.
        """
        m = (mask.reshape(-1) != 0).to(torch.int8).cpu()
        pad = torch.zeros(1, dtype=torch.int8)
        change = torch.diff(m, prepend=pad, append=pad)
        starts = (change == 1).nonzero(as_tuple=True)[0]
        ends = (change == -1).nonzero(as_tuple=True)[0]
        lengths, counts = torch.unique(ends - starts, return_counts=True)
        return dict(zip(lengths.tolist(), counts.tolist()))
