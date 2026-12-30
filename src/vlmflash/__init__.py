"""vlmflash: Neuron Chunking, I/O-efficient activation sparsification.

Reference implementation of "VLM in a flash: I/O-Efficient Sparsification
of Vision-Language Model via Neuron Chunking" (NeurIPS 2025,
arXiv:2511.18692).
"""

from importlib.metadata import PackageNotFoundError, version

from .latency import LatencyTable, bundled_profiles
from .linear import (
    DEFAULT_INCLUDE,
    AttachHandle,
    Policy,
    Record,
    SparseLinear,
    attach,
    enabled,
    layerwise_sparsity,
    sparsity_map,
)
from .offload import offload
from .policy import (
    ChunkParams,
    ChunkPolicy,
    Selection,
    TopKPolicy,
    load_chunk_params,
    select_chunks,
    select_topk,
)
from .reorder import FrequencyProfiler, load_orders, save_orders

try:
    __version__ = version("vlmflash")
except PackageNotFoundError:  # pragma: no cover - source tree without install
    __version__ = "0.0.0"

__all__ = [
    "AttachHandle",
    "ChunkParams",
    "ChunkPolicy",
    "DEFAULT_INCLUDE",
    "FrequencyProfiler",
    "LatencyTable",
    "Policy",
    "Record",
    "Selection",
    "SparseLinear",
    "TopKPolicy",
    "attach",
    "bundled_profiles",
    "enabled",
    "layerwise_sparsity",
    "load_chunk_params",
    "load_orders",
    "offload",
    "save_orders",
    "select_chunks",
    "select_topk",
    "sparsity_map",
]
