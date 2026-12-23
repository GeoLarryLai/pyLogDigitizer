# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""panel_layers: the picture under a stored curve, in four looks, cut to the depth window on screen.

The track image a curve was traced on (the panel) is kept in the project: B/<curve>/panel (with the printed grid) and
B/<curve>/clean (grid removed, what the tracer sees). Both are bit-packed, so a window is cut out of the packed rows and
only that window is ever unpacked. The original scan is read from the scan file, through the stored straightening, for the
window only. Nothing is cached here: one small window per request, thinned to the pixels the screen can show.

Looks (kind): nogrid_faint = grid removed over a faint grid, straight = straightened with grid, nogrid = grid removed only,
original = the scan before straightening.
"""
from __future__ import annotations

import io

import numpy as np

KINDS = ("nogrid_faint", "straight", "nogrid", "original")
FAINT = 0.30                    # strength of the grid under the grid-removed ink
MAX_SIDE = 2400


def pack_ink(panel) -> np.ndarray:
    a = np.asarray(panel)
    return (a > 0) if a.dtype == bool or a.max() <= 1 else (a < 128)


def save_panel_images(store, key: str, panel, geo: dict | None) -> None:
    """Keep the panel (with grid) and where it sits on the section in the project, next to the clean mask."""
    from .pipeline import put_mask
    if panel is not None:
        put_mask(store, f"B/{key}/panel", pack_ink(panel))
    if geo:
        store.put_array(f"B/{key}/edge_l", np.asarray(geo["left"], np.float32))
        store.put_array(f"B/{key}/edge_r", np.asarray(geo["right"], np.float32))


class PackedMask:
    """Bit-packed 2D boolean mask (H, W) that unpacks only requested row slices on demand."""

    __slots__ = ("_packed", "shape")

    def __init__(self, packed: np.ndarray, shape: tuple[int, int]):
        self._packed = packed
        self.shape = (int(shape[0]), int(shape[1]))

    def __len__(self) -> int:
        return self.shape[0]

    def rows(self, r0: int, r1: int) -> np.ndarray:
        h, w = self.shape
        r0, r1 = max(0, int(r0)), min(h, int(r1))
        if r1 <= r0:
            return np.zeros((0, w), bool)
        return np.unpackbits(self._packed[r0:r1], axis=1, count=w).astype(bool)

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(self.shape[0])
            sub = self._packed[start:stop:step] if step != 1 else self._packed[start:stop]
            return np.unpackbits(sub, axis=1, count=self.shape[1]).astype(bool)
        if isinstance(key, (int, np.integer)):
            k = int(key)
            if k < 0:
                k += self.shape[0]
            return np.unpackbits(self._packed[k:k + 1], axis=1, count=self.shape[1])[0].astype(bool)
        if isinstance(key, tuple) and len(key) == 2:
            rkey, ckey = key
            if isinstance(rkey, (int, np.integer)):
                return self[rkey][ckey]
            return self[rkey][:, ckey]
        return self.to_bool()[key]

    def to_bool(self) -> np.ndarray:
        return self.rows(0, self.shape[0])


def load_packed_mask(store, name: str) -> PackedMask | None:
    """Load a stored bit-packed mask without unpacking it; None when it is not stored."""
    if not store.has_array(name):
        return None
    h, w = (int(v) for v in store.get_array(name + "_shape"))
    return PackedMask(store.get_array(name), (h, w))


def mask_rows(store, name: str, r0: int, r1: int, *, cache: dict | None = None):
    """Rows r0..r1 of a stored bit-packed mask (bool), without unpacking the rest; None when it is not stored."""
    if cache is not None:
        if name not in cache:
            cache[name] = load_packed_mask(store, name)
        pm = cache[name]
        return None if pm is None else pm.rows(r0, r1)
    if not store.has_array(name):
        return None
    h, w = (int(v) for v in store.get_array(name + "_shape"))
    r0, r1 = max(0, int(r0)), min(h, int(r1))
    if r1 <= r0:
        return np.zeros((0, w), bool)
    return np.unpackbits(store.get_array(name)[r0:r1], axis=1, count=w).astype(bool)


def panel_shape(store, key: str):
    for n in (f"B/{key}/clean", f"B/{key}/panel"):
        if store.has_array(n + "_shape"):
            return tuple(int(v) for v in store.get_array(n + "_shape"))
    return None


def panel_rows(store, key: str, r0: int, r1: int, *, cache: dict | None = None):
    """The panel with grid, rows r0..r1: from the project, else from the cache png of older projects."""
    a = mask_rows(store, f"B/{key}/panel", r0, r1, cache=cache)
    if a is not None:
        return a
    from .pipeline import panel_path
    p = panel_path(store, key)
    if p.exists():
        from PIL import Image
        return np.asarray(Image.open(p).convert("L"))[int(r0):int(r1)] < 128
    return None


def save_original_link(store, key: str, link: dict) -> dict:
    """The little the Scan layer needs for one curve: the scan path, the grid that straightened it and the evened rows."""
    lat, rows = link.get("lattice"), link.get("rows")
    out = dict(scan=str(link["scan"]))
    if lat is not None:
        for nm in ("X", "Y", "u", "v"):
            store.put_array(f"B/{key}/o_{nm}", np.asarray(getattr(lat, nm), float))
        out["lattice_shape"] = [int(lat.shape[0]), int(lat.shape[1])]
    if rows is not None:
        store.put_array(f"B/{key}/o_rows", np.asarray(rows, np.float32)); out["rows"] = True
    return out


def available(store, key: str, info: dict) -> dict:
    nog = store.has_array(f"B/{key}/clean")
    pan = store.has_array(f"B/{key}/panel")
    if not pan:
        from .pipeline import panel_path
        pan = panel_path(store, key).exists()
    orig = False
    link = info.get("orig")
    if link and store.has_array(f"B/{key}/edge_l") and info.get("panel_geo"):
        from pathlib import Path
        orig = Path(link["scan"]).exists()
    elif store.has_array(f"B/{key}/edge_l") and info.get("panel_geo"):
        sid = key.split("/")[0]
        try:
            s = store.section(sid)
            from pathlib import Path
            orig = Path(s["scan"]).exists() and (not s["info"].get("straightened") or store.has_array(f"A/{sid}/lattice_X"))
        except Exception:
            orig = False
    return dict(nogrid_faint=nog, straight=pan, nogrid=nog, original=orig)


def _area(a: np.ndarray, w: int, h: int) -> np.ndarray:
    """uint8 picture (0..255, 255 = ink) shrunk to w x h by area averaging (kept as it is when already that small)."""
    import cv2
    a = a.astype(np.uint8) * 255 if a.dtype == bool else a
    if a.shape[0] == h and a.shape[1] == w:
        return a
    return cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)


def original_window(store, key: str, info: dict, r0: float, r1: float, W: int, w: int, h: int):
    """The scan before straightening, seen through the panel: for every output pixel the panel position is turned into a
    position on the straightened section (the track edges kept with the trace) and then, through the stored lattice, into
    the scan. About as exact as the track edges are; the stretch asked for is the only part read."""
    import cv2
    from pylogdigitizer.scan_io import load_ink
    link = info.get("orig"); geo = info["panel_geo"]
    sid = key.split("/")[0]
    s = dict(scan=link["scan"], row0=0, info=dict(straightened=bool(link.get("lattice_shape")))) if link else store.section(sid)
    el, er = store.get_array(f"B/{key}/edge_l"), store.get_array(f"B/{key}/edge_r")
    step = float(geo["step"]); row0 = float(geo["row0"])
    oh, ow = min(2 * h, MAX_SIDE // 2), min(2 * w, MAX_SIDE // 2)
    pr = r0 + (np.arange(oh) + 0.5) / oh * (r1 - r0)
    pc = (np.arange(ow) + 0.5) / ow * W
    gi = np.arange(len(el)) * step
    l = np.interp(pr, gi, el); r = np.interp(pr, gi, er)
    u = (l[:, None] + (pc[None, :] / W) * (r - l)[:, None]).astype(np.float32)
    v = np.broadcast_to((row0 + pr)[:, None].astype(np.float32), u.shape)
    if link and link.get("rows"):          # the straightened rows were evened: back to the rows before that
        rows = store.get_array(f"B/{key}/o_rows")
        v = np.interp(v, np.arange(len(rows)), rows).astype(np.float32)
    if s["info"].get("straightened"):
        from pylogdigitizer.grid_rectify import Lattice
        g = (lambda k: store.get_array(f"B/{key}/o_{k}")) if link else (lambda k: store.get_array(f"A/{sid}/lattice_{k}"))
        shape = link["lattice_shape"] if link else s["info"]["lattice_shape"]
        lat = Lattice(g("X"), g("Y"), g("u"), g("v"), tuple(shape))
        mx, my = lat.to_sheet(u, v); my = my + float(s["row0"] or 0)
    else:
        mx, my = u.astype(float), v.astype(float)
    x0, y0 = int(max(0, np.floor(np.nanmin(mx)) - 2)), int(max(0, np.floor(np.nanmin(my)) - 2))
    x1, y1 = int(np.ceil(np.nanmax(mx)) + 3), int(np.ceil(np.nanmax(my)) + 3)
    ink = load_ink(s["scan"], crop=(x0, y0, x1, y1))
    out = cv2.remap(ink.astype(np.uint8) * 255, (mx - x0).astype(np.float32), (my - y0).astype(np.float32),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return _area(out, w, h)


def render_layer(store, key: str, info: dict, kind: str, rows: tuple[float, float], w: int, h: int, *, mask_cache: dict | None = None):
    """PNG bytes (black ink, transparent paper) of panel rows [r0, r1) for one look, w x h pixels; None when the look is not stored."""
    from PIL import Image
    if kind not in KINDS:
        raise ValueError("unknown layer")
    shape = panel_shape(store, key)
    if shape is None:
        return None
    H, W = shape
    r0, r1 = max(0, int(np.floor(rows[0]))), min(H, int(np.ceil(rows[1])))
    if r1 - r0 < 2:
        return None
    w, h = max(8, min(int(w), W, MAX_SIDE)), max(8, min(int(h), r1 - r0, MAX_SIDE))
    if kind == "original":
        if not available(store, key, info)["original"]:
            return None
        a = original_window(store, key, info, r0, r1, W, w, h)
    else:
        a = np.zeros((h, w), np.uint8)
        if kind != "straight":
            c = mask_rows(store, f"B/{key}/clean", r0, r1, cache=mask_cache)
            if c is None:
                return None
            a = _area(c, w, h)
        if kind != "nogrid":
            p = panel_rows(store, key, r0, r1, cache=mask_cache)
            if p is None:
                return None
            ps = _area(p, w, h)
            a = ps if kind == "straight" else np.maximum(a, (ps * FAINT).astype(np.uint8))
    img = Image.merge("LA", (Image.new("L", (w, h), 0), Image.fromarray(a)))
    buf = io.BytesIO(); img.save(buf, "PNG", compress_level=1)
    return buf.getvalue()
