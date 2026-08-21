"""One measurement at a time.

Two of these scripts reading the same drive at once contend for it, and the
numbers come out lower and noisier with nothing in the output to say why. Every
script that times the drive takes this lock and refuses to start if another
holds it.

Override with ``VLMFLASH_NO_LOCK=1`` if you are deliberately measuring
concurrent load.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import tempfile

PATH = os.environ.get("VLMFLASH_LOCK", os.path.join(tempfile.gettempdir(), "vlmflash-bench.lock"))


@contextlib.contextmanager
def exclusive(what: str):
    """Hold the measurement lock for the duration, or exit with a message."""
    if os.environ.get("VLMFLASH_NO_LOCK") == "1":
        yield
        return
    handle = open(PATH, "a+")
    try:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.seek(0)
            holder = handle.read().strip() or "another process"
            raise SystemExit(
                f"{PATH} is held by {holder}, so the drive is already busy. "
                "Wait for it, or set VLMFLASH_NO_LOCK=1 to measure under load anyway."
            )
        handle.seek(0)
        handle.truncate()
        handle.write(f"pid {os.getpid()}: {what}")
        handle.flush()
        yield
    finally:
        handle.close()
