"""JIT-compiled native extension (optional).

The native kernels are compiled with ``torch.utils.cpp_extension.load`` on
first use and cached by torch (typically under ``~/.cache/torch_extensions``).
``pip install vlmflash`` itself never compiles anything: without a C++
toolchain, chunk selection falls back to pure PyTorch, and flash mode
(which has no fallback) raises with a clear message.

Set ``VLMFLASH_NATIVE=0`` to disable the native path entirely.
"""

from __future__ import annotations

import functools
import importlib.resources
import os
import warnings


def unavailable_reason() -> str:
    """Why :func:`native` returned None, phrased for the person who ran this."""
    if os.environ.get("VLMFLASH_NATIVE", "1") == "0":
        return "the native kernel is switched off (VLMFLASH_NATIVE=0)"
    return ("the native kernel is not built; run `python3 -m vlmflash build`, "
            "which needs a C++ toolchain")


@functools.cache
def native():
    """The compiled extension module, or None when unavailable/disabled."""
    if os.environ.get("VLMFLASH_NATIVE", "1") == "0":
        return None
    try:
        import shutil

        import torch
        from torch.utils.cpp_extension import load

        # native.cc has no CUDA kernels. Linking CUDA only enables the GPU
        # sort and pinned-memory fast paths. Only ask for it when the *toolkit*
        # (not just the driver) is present, else the build would fail.
        # Docker builds do not have the NVIDIA runtime, so is_available() is
        # false there even for a CUDA-capable Jetson image. The image sets the
        # explicit override and fails its build if the CUDA toolchain is absent.
        want_cuda = torch.cuda.is_available() or os.environ.get("VLMFLASH_FORCE_CUDA") == "1"
        with_cuda = want_cuda and (
            shutil.which("nvcc") is not None or os.environ.get("CUDA_HOME")
        )
        source = importlib.resources.files("vlmflash") / "csrc" / "native.cc"
        with importlib.resources.as_file(source) as path:
            return load(
                name="vlmflash_native",
                sources=[str(path)],
                extra_cflags=["-O3"],
                with_cuda=with_cuda,
                verbose=os.environ.get("VLMFLASH_NATIVE_VERBOSE", "0") == "1",
            )
    except Exception as e:  # missing compiler, headers, ...
        warnings.warn(
            f"vlmflash native extension unavailable, using pure-PyTorch fallback ({e})",
            RuntimeWarning,
            stacklevel=2,
        )
        return None
