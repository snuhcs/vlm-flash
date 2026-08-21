"""Build or inspect the optional C++ kernel.

    python3 -m vlmflash build      compile it now and report where it landed
    python3 -m vlmflash status     say whether it is available, and why not

Building is separate from using. Once built, torch caches the result and every
later import picks it up. ``VLMFLASH_NATIVE=0`` in the environment makes the
library and all the scripts ignore it, and ``select_chunks(..., impl=...)``
chooses per call.
"""

from __future__ import annotations

import os
import sys


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    action = argv[0] if argv else "status"
    if action not in ("build", "status"):
        print(__doc__)
        return 2

    if action == "build":
        os.environ.pop("VLMFLASH_NATIVE", None)

    from ._native import native

    ext = native()
    if ext is None:
        disabled = os.environ.get("VLMFLASH_NATIVE") == "0"
        print("native kernel: unavailable" + (" (VLMFLASH_NATIVE=0)" if disabled else ""))
        if not disabled:
            print("chunk selection will use PyTorch, and reading weights from disk "
                  "needs the kernel and will raise. Building it takes a C++ toolchain, "
                  "python3-dev and ninja on PATH. Rerun with -W error::UserWarning to "
                  "see the compiler error.")
        return 1

    print(f"native kernel: ready ({ext.__file__})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
