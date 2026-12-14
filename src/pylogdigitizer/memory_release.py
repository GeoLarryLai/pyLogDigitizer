# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""memory: hand freed memory back to the operating system (the allocator keeps it otherwise, so peaks pile up)."""
from __future__ import annotations
import ctypes
import gc
import sys
import time

_last = [0.0]


def release_memory(min_interval: float = 0.0) -> None:
    """Collect garbage and ask the C allocator to return free pages (macOS and Linux with glibc; elsewhere only the collection). Results never change."""
    if time.time() - _last[0] < min_interval:
        return
    _last[0] = time.time()
    gc.collect()
    try:
        if sys.platform == "darwin":
            ctypes.CDLL("libSystem.B.dylib").malloc_zone_pressure_relief(None, 0)
        elif sys.platform.startswith("linux"):
            ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass
