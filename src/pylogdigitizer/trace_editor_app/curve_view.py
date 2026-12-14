# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""curve_view: cut a depth window out of a curve and thin it for the screen. The stored values are never changed."""
from __future__ import annotations

import numpy as np


def window(depth: np.ndarray, top: float, bottom: float) -> slice:
    """Rows of a depth-sorted curve inside [top, bottom], plus one row each side so the line leaves the window."""
    i0 = max(0, int(np.searchsorted(depth, top, "left")) - 1)
    i1 = min(len(depth), int(np.searchsorted(depth, bottom, "right")) + 1)
    return slice(i0, max(i0, i1))


def decimate(depth: np.ndarray, value: np.ndarray, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    """At most about max_points points: each chunk keeps its lowest and highest value (spikes stay), and a chunk that
    holds empty rows keeps a break (NaN) where the empty stretch starts and ends, so a line never bridges a gap."""
    n = len(depth)
    if n <= max_points or max_points < 8:
        return depth, value
    k = int(np.ceil(n / (max_points / 3.0)))
    m = -(-n // k); pad = m * k - n
    vp = np.concatenate([value, np.full(pad, np.nan)]).reshape(m, k)
    fin = np.isfinite(vp); anyf = fin.any(1)
    lo = np.where(fin, vp, np.inf).argmin(1); hi = np.where(fin, vp, -np.inf).argmax(1)
    base = np.arange(m) * k
    last = np.full(m, k - 1); last[-1] = k - 1 - pad
    rows = np.arange(m)
    slots = np.stack([base, np.minimum(lo, hi) + base, np.maximum(lo, hi) + base, base + last], 1)       # break, low/high in depth order, break
    use = np.stack([~fin[:, 0], anyf, anyf & (lo != hi), anyf & ~fin[rows, last]], 1)
    idx = np.minimum(slots[use], n - 1)
    isbreak = np.zeros_like(use); isbreak[:, 0] = isbreak[:, 3] = True
    v = np.where(isbreak[use], np.nan, value[idx])
    return depth[idx], v


def to_lists(depth: np.ndarray, value: np.ndarray, digits: int = 5) -> dict:
    """JSON-ready: empty rows become null."""
    v = np.round(np.asarray(value, float), digits).astype(object); v[~np.isfinite(np.asarray(value, float))] = None
    return dict(d=np.round(np.asarray(depth, float), 3).tolist(), v=v.tolist())


def series(depth: np.ndarray, value: np.ndarray, top: float, bottom: float, max_points: int) -> dict:
    sl = window(depth, top, bottom)
    d, v = decimate(depth[sl], value[sl], max_points)
    return to_lists(d, v)
