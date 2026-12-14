# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""straighten: optional straightening of crooked scans (rotated, sheared or bent paper) before the
track and depth step.

Auto: the scan segmenter labels grid pixels in a few row bands down the sheet. In every band and
column strip the tilt of the track lines (vertical) and of the depth lines (horizontal) is measured
by a projection-profile search. The tilts are integrated into a coarse control grid (a
:class:`pylogdigitizer.grid_rectify.Lattice`): node ``(i, j)`` is where rectified point
``(u[j], v[i])`` sits on the sheet. The image is then warped piecewise (bilinear per lattice cell),
so depth lines become horizontal and track lines vertical; this is more than one global rotation.

Manual: the nodes are the control points. Drag one so the guide lines follow the scan's real
lines, add a guide row or column, or delete one; the warp follows.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np

from pylogdigitizer import grid_rectify as gr
from pylogdigitizer.grid_rectify import Lattice

MAX_DEG = 4.0


# ----------------------------------------------------------------------------- tilt measurement
def line_angle(ys: np.ndarray, xs: np.ndarray, max_deg: float = MAX_DEG) -> tuple[float, float]:
    """Tilt (degrees) of lines running along y through the pixels (ys, xs): the angle ``a`` that makes
    ``x - tan(a) * (y - mean y)`` sharpest (sum of squared 1-px histogram counts). Returns
    (angle, strength); strength = best score / score at the worst angle (1 = no lines)."""
    if len(xs) < 50:
        return float("nan"), 1.0
    ys = ys - ys.mean(); x0 = xs.min() - int(abs(np.tan(np.deg2rad(max_deg)) * np.abs(ys).max())) - 2

    def score(a):            # linear split between the two nearest 1-px bins, lightly smoothed (no sub-pixel bias)
        q = xs - x0 - np.tan(np.deg2rad(a)) * ys; lo = np.floor(q).astype(np.int64); w = q - lo; n = int(q.max()) + 3
        h = np.bincount(lo, 1 - w, n) + np.bincount(lo + 1, w, n)
        return float(np.square(np.convolve(h, (0.25, 0.5, 0.25))).sum())
    A = np.arange(-max_deg, max_deg + 1e-9, 0.1); S = np.array([score(a) for a in A])
    k = int(S.argmax()); a0 = float(A[k]); t0 = np.tan(np.deg2rad(a0))
    # refine: give every pixel to its line (histogram peak within 2 px), then one least-squares slope
    # with a separate intercept per line (sub-pixel exact, unlike the 0.1 degree search)
    q = xs - x0 - t0 * ys; n = int(q.max()) + 3
    h = np.convolve(np.bincount(np.round(q).astype(np.int64), minlength=n), (0.25, 0.5, 0.25), "same")
    pk = np.flatnonzero((h[1:-1] >= h[:-2]) & (h[1:-1] > h[2:]) & (h[1:-1] > 0.2 * h.max())) + 1
    if len(pk):
        lab = np.searchsorted(pk, q); lab = np.clip(lab, 1, len(pk) - 1) if len(pk) > 1 else np.zeros(len(q), int)
        if len(pk) > 1:
            lab = np.where(np.abs(q - pk[lab - 1]) < np.abs(q - pk[lab]), lab - 1, lab)
        ok = np.abs(q - pk[lab]) <= 2
        if ok.sum() > 20:
            dy = ys[ok] - (np.bincount(lab[ok], ys[ok]) / np.maximum(np.bincount(lab[ok]), 1))[lab[ok]]
            dx = xs[ok] - (np.bincount(lab[ok], xs[ok]) / np.maximum(np.bincount(lab[ok]), 1))[lab[ok]]
            if (dy * dy).sum() > 0:
                a1 = float(np.rad2deg(np.arctan((dy * dx).sum() / (dy * dy).sum())))
                if abs(a1 - a0) <= 0.15:
                    a0 = a1
    return a0, float(S.max() / max(S.min(), 1.0))


def _masks(ink: np.ndarray, model: str | None):
    """(vertical-line mask, horizontal-line mask) of one band. With a model: track lines from the
    grid class; depth lines from ink the model does not call curve (on tilted scans the model labels
    part of the thin depth lines as text). Without a model: line filters on the ink only."""
    lab = None
    if model:
        try:
            from pylogdigitizer.scan_segmenter import label_scan
            lab = label_scan(ink, model)
        except Exception:          # no onnxruntime / bad model file: plain line filters
            lab = None
    L = max(61, min(151, ink.shape[0] // 3))
    if lab is None:
        return gr.line_response(ink, "v", L, tilt=4), gr.line_response(ink, "h", 61, tilt=2)
    return (gr.line_response(lab == 1, "v", L, tilt=4),
            gr.line_response(ink & (lab != 2), "h", 61, tilt=2))


def measure(ink: np.ndarray, model: str | None = "default", every: int = 1000, band: int = 384,
            strip: int = 400, progress=None) -> dict:
    """Tilt of track lines (``av``) and depth lines (``ah``) per row band x column strip (degrees,
    NaN where too few line pixels). ``model``: segmenter path, "default" (bundled) or None."""
    if model == "default":
        from pylogdigitizer.scan_segmenter import default_model
        model = default_model()
    ink = np.asarray(ink, bool); H, W = ink.shape
    nb = max(3, int(round(H / every)) + 1); band = min(band, H // nb if H // nb >= 64 else H)
    yc = np.linspace(band / 2, H - band / 2, nb)
    ns = max(1, int(round(W / strip))); xe = np.linspace(0, W, ns + 1).astype(int)
    av = np.full((nb, ns), np.nan); ah = np.full((nb, ns), np.nan)
    pv = np.zeros((nb, W), np.float32)                    # track-line column profile per band (sideways anchor)
    for i, y in enumerate(yc):
        if progress:
            progress(i, nb, f"measuring line tilt, band {i + 1} of {nb}")
        a = int(max(0, round(y - band / 2))); b = min(H, a + band)
        mv, mh = _masks(ink[a:b], model)
        pv[i] = mv.sum(0)
        for j in range(ns):
            ys, xs = np.nonzero(mv[:, xe[j]:xe[j + 1]])
            ang, st = line_angle(ys.astype(float), xs.astype(float))
            if st > 1.3 and len(xs) > band:
                av[i, j] = ang
            ys, xs = np.nonzero(mh[:, xe[j]:xe[j + 1]])      # depth lines run along x: swap the axes
            ang, st = line_angle(xs.astype(float), ys.astype(float))
            if st > 1.3 and len(xs) > 0.5 * (xe[j + 1] - xe[j]):
                ah[i, j] = ang
    return dict(yc=yc, xc=(xe[:-1] + xe[1:]) / 2, xe=xe, av=av, ah=ah, pv=pv, shape=(H, W), band=band)


def summary(m: dict) -> dict:
    """Median and max |tilt| (degrees) of the track lines and depth lines over all measured cells."""
    out = {}
    for k, name in (("av", "track_lines"), ("ah", "depth_lines")):
        a = np.abs(m[k][np.isfinite(m[k])])
        out[name] = dict(median=round(float(np.median(a)), 3) if a.size else None,
                         p95=round(float(np.percentile(a, 95)), 3) if a.size else None,
                         max=round(float(a.max()), 3) if a.size else None, n=int(a.size))
    return out


def _band_tilt(a: np.ndarray) -> np.ndarray:
    """One tilt per band: median over the column strips, empty bands from their neighbours, then a
    3-band median so one bad band does not bend the sheet."""
    with np.errstate(all="ignore"):
        t = np.array([np.median(r[np.isfinite(r)]) if np.isfinite(r).any() else np.nan for r in a])
    ok = np.isfinite(t)
    if not ok.any():
        return np.zeros(len(t))
    idx = np.arange(len(t)); t = np.interp(idx, idx[ok], t[ok])
    if len(t) >= 3:
        p = np.r_[t[0], t, t[-1]]; t = np.median(np.stack([p[:-2], p[1:-1], p[2:]]), axis=0)
    return t


# ----------------------------------------------------------------------------- control grid
def lattice_from_tilts(m: dict, pad: bool = True, max_pad: int = 800) -> Lattice:
    """Control grid from measured tilts: one guide row per band (plus the sheet top and bottom) and
    guide columns at the sheet left, centre and right. Paper bends along the feed, not across it, so
    each band gets one track-line tilt and one depth-line tilt (strip medians): the track-line tilt is
    integrated down the sheet from the middle row (a sideways shift per row, track widths kept), the
    depth-line tilt sets each guide row's slope. With ``pad`` the output grows so straightened
    content is not cut off at the edges."""
    H, W = m["shape"]
    tv = np.tan(np.deg2rad(_band_tilt(m["av"]))); th = np.tan(np.deg2rad(_band_tilt(m["ah"])))
    tv = np.r_[tv[0], tv, tv[-1]]; th = np.r_[th[0], th, th[-1]]
    y = np.r_[0.0, m["yc"], H - 1.0]; x = np.array([0.0, (W - 1) / 2, W - 1.0])
    nr = len(y); kr = nr // 2
    s = np.zeros(nr)                                      # sideways shift of each guide row
    for k in range(kr, nr - 1):
        s[k + 1] = s[k] + 0.5 * (tv[k] + tv[k + 1]) * (y[k + 1] - y[k])
    for k in range(kr, 0, -1):
        s[k - 1] = s[k] - 0.5 * (tv[k] + tv[k - 1]) * (y[k] - y[k - 1])
    if m.get("pv") is not None:
        s = _anchor(s, np.asarray(m["pv"], float), kr, tv, y)
    X = x[None, :] + s[:, None]
    Y = y[:, None] + th[:, None] * (X - X[:, 1:2])
    lat = Lattice(X, Y, x.copy(), y.copy(), (H, W))
    return padded(lat, (H, W), max_pad) if pad else lat


def _anchor(s: np.ndarray, pv: np.ndarray, kr: int, tv: np.ndarray, y: np.ndarray, win: int = 12) -> np.ndarray:
    """Pin each band's sideways shift to where its track lines really are (profile match against the
    middle band, within ``win`` px of the integrated shift), so small tilt errors do not add up into
    a drift of the track edges down a long sheet. The sheet top / bottom rows follow their band."""
    s = s.copy(); ref = pv[kr - 1] - pv[kr - 1].mean(); W = len(ref)
    for i in range(len(pv)):
        p = pv[i] - pv[i].mean(); c0 = int(round(s[i + 1])); best, sc = None, []
        for d in range(c0 - win, c0 + win + 1):
            a, b = max(0, d), min(W, W + d)               # band content at x + d matches ref at x
            sc.append(float(np.dot(p[a:b], ref[a - d:b - d])) if b - a > W // 2 else -np.inf)
        sc = np.array(sc); k = int(np.argmax(sc))
        if np.isfinite(sc[k]) and sc[k] > 0 and 0 < k < len(sc) - 1:
            l, r = sc[k - 1], sc[k + 1]; den = l - 2 * sc[k] + r
            best = c0 - win + k + (0.5 * (l - r) / den if den < 0 else 0.0)
        if best is not None:
            s[i + 1] = best
    s[0] = s[1] - tv[1] * (y[1] - y[0]); s[-1] = s[-2] + tv[-2] * (y[-1] - y[-2])
    return s - s[kr]


def padded(lat: Lattice, sheet_shape: tuple[int, int], max_pad: int = 800) -> Lattice:
    """Shift / grow the rectified frame so the sheet edges land inside it (at most ``max_pad`` px a side)."""
    H, W = sheet_shape
    du = lat.X - lat.u[None, :]; dv = lat.Y - lat.v[:, None]
    l = int(np.clip(np.ceil(du[:, 0].max()), 0, max_pad)); r = int(np.clip(np.ceil(-du[:, -1].min()), 0, max_pad))
    t = int(np.clip(np.ceil(dv[0].max()), 0, max_pad)); b = int(np.clip(np.ceil(-dv[-1].min()), 0, max_pad))
    return Lattice(lat.X.copy(), lat.Y.copy(), lat.u + l, lat.v + t, (H + t + b, W + l + r))


def detect(ink: np.ndarray, model: str | None = "default", progress=None, **kw) -> tuple[Lattice, dict]:
    """Auto step: measure tilts and build the control grid. Returns (lattice, measurement)."""
    m = measure(ink, model, progress=progress, **kw)
    return lattice_from_tilts(m), m


def identity(shape: tuple[int, int], rows: int = 5, cols: int = 3) -> Lattice:
    """A flat control grid (no warp): the start for a fully manual straightening."""
    H, W = shape
    y = np.linspace(0, H - 1, rows); x = np.linspace(0, W - 1, cols)
    X, Y = np.meshgrid(x, y)
    return Lattice(X, Y, x.copy(), y.copy(), (H, W))


def is_flat(lat: Lattice, tol: float = 1.0) -> bool:
    """True when every node keeps the same offset from its rectified place (no warp, at most a shift)."""
    dx = lat.X - lat.u[None, :]; dy = lat.Y - lat.v[:, None]
    return bool(np.ptp(dx) <= tol and np.ptp(dy) <= tol)


# ----------------------------------------------------------------------------- manual edits
def move_node(lat: Lattice, i: int, j: int, x: float, y: float) -> Lattice:
    """Move control point (i, j) to sheet (x, y)."""
    return lat.move_node(int(i), int(j), float(x), float(y))


def add_row(lat: Lattice, x: float, y: float) -> Lattice:
    """New guide row through sheet (x, y); its nodes start on the current warp (nothing moves yet)."""
    uu, vv = lat.to_rectified(np.array([x]), np.array([y])); v = float(vv[0])
    if np.min(np.abs(lat.v - v)) < 2:
        return lat
    k = int(np.searchsorted(lat.v, v)); xs, ys = lat.to_sheet(lat.u, np.full_like(lat.u, v))
    return Lattice(np.insert(lat.X, k, xs, 0), np.insert(lat.Y, k, ys, 0), lat.u.copy(), np.insert(lat.v, k, v), lat.shape)


def add_col(lat: Lattice, x: float, y: float) -> Lattice:
    """New guide column through sheet (x, y)."""
    uu, vv = lat.to_rectified(np.array([x]), np.array([y])); u = float(uu[0])
    if np.min(np.abs(lat.u - u)) < 2:
        return lat
    k = int(np.searchsorted(lat.u, u)); xs, ys = lat.to_sheet(np.full_like(lat.v, u), lat.v)
    return Lattice(np.insert(lat.X, k, xs, 1), np.insert(lat.Y, k, ys, 1), np.insert(lat.u, k, u), lat.v.copy(), lat.shape)


def delete_row(lat: Lattice, i: int) -> Lattice:
    if lat.X.shape[0] <= 2:
        raise ValueError("keep at least two guide rows")
    return Lattice(np.delete(lat.X, i, 0), np.delete(lat.Y, i, 0), lat.u.copy(), np.delete(lat.v, i), lat.shape)


def delete_col(lat: Lattice, j: int) -> Lattice:
    if lat.X.shape[1] <= 2:
        raise ValueError("keep at least two guide columns")
    return Lattice(np.delete(lat.X, j, 1), np.delete(lat.Y, j, 1), np.delete(lat.u, j), lat.v.copy(), lat.shape)


# ----------------------------------------------------------------------------- even depth lines
def even_rows_map(ink: np.ndarray, min_lines: int = 10, tol: float = 0.15) -> tuple:
    """Full orthorectification, the vertical part: after straightening the depth lines are level but
    their spacing still follows the paper / film stretch (a few %). Find the depth lines (peaks of
    the row ink profile above its running median; dotted lines count too), split them into runs of
    one line spacing (a new run where the spacing changes by > ``tol``, e.g. a 2" and a 5" log on
    one sheet), and place the lines of each run at an exact multiple of that run's spacing (lines
    hidden by a curve count as missing multiples; the run keeps its length). A run that does not fit
    one spacing is left alone. Returns (source row of every output row, info) or (None, info) when
    nothing is evened. Rows only move up / down: track lines are not touched."""
    ink = np.asarray(ink, bool); H, W = ink.shape
    p = ink.sum(1) / W
    dt = p - np.median(np.lib.stride_tricks.sliding_window_view(np.pad(p, 20, mode="edge"), 41), axis=1)
    thr = 0.35 * np.percentile(dt, 99.5)
    rows = (np.flatnonzero((dt[1:-1] >= dt[:-2]) & (dt[1:-1] > dt[2:]) & (dt[1:-1] > thr)) + 1).astype(float)
    info = dict(n_lines=len(rows), runs=[])
    if len(rows) < min_lines or thr <= 0:
        return None, info
    runs, cur, one = [], [0], []
    for j in range(1, len(rows)):
        g = rows[j] - rows[cur[-1]]
        ref = np.median(one[-10:]) if len(one) >= 3 else None
        if ref is None:                       # start of a run: three equal steps in a row
            cur.append(j); one.append(g)
            if len(one) == 3 and np.ptp(one) > tol * np.median(one):
                cur, one = cur[-1:], []
            continue
        k = round(g / ref)
        if 1 <= k <= 6 and abs(g - k * ref) <= tol * ref:
            cur.append(j)
            if k == 1:
                one.append(g)
        elif g > 6.5 * ref:                   # long gap (header, blank, other log): new run here
            runs.append(cur); cur, one = [j], []
        # else: a curve or text peak between two lines - skip it
    runs.append(cur)
    split = []                                # cut a run where its lines jump off one spacing
    for r in runs:
        while len(r) >= min_lines:
            y = rows[r]; g = np.diff(y); k = np.maximum(1, np.round(g / np.median(g)))
            res = y - (y[0] + float(np.sum(g) / np.sum(k)) * np.r_[0, np.cumsum(k)])
            jump = np.abs(np.diff(res)); i = int(jump.argmax())
            if jump[i] <= 0.35 * np.median(g):
                split.append(r); break
            split.append(r[:i + 1]); r = r[i + 1:]
    runs = split
    src, out, shift = [0.0], [0.0], 0.0
    for r in runs:
        if len(r) < min_lines:
            continue
        y = rows[r]; g = np.diff(y); sp0 = np.median(g); k = np.maximum(1, np.round(g / sp0))
        sp = float(np.sum(g) / np.sum(k))                  # keeps the run's length: no drift at its ends
        K = np.r_[0, np.cumsum(k)]
        res = y - (y[0] + sp * K)
        jump = np.abs(np.diff(res))
        if jump.max() > 0.35 * sp:                        # not one clean spacing: leave it alone
            info.setdefault("left_alone", []).append(dict(row0=float(y[0]), row1=float(y[-1]), n=len(r),
                                                          jump_px=round(float(jump.max()), 1), at=float(y[int(jump.argmax())])))
            continue
        o = y[0] + shift + sp * K
        src += list(y); out += list(o); shift = o[-1] - y[-1]
        info["runs"].append(dict(row0=float(y[0]), row1=float(y[-1]), n=len(r), spacing=round(sp, 2),
                                 max_move_px=round(float(np.abs(res).max()), 1),
                                 lines=[dict(src=float(yi), dst=float(oi),
                                             move_px=round(float(oi - yi), 1))
                                        for yi, oi in zip(y, o)]))
    info["max_move_px"] = max((r["max_move_px"] for r in info["runs"]), default=0)
    if not info["runs"]:
        return None, info
    src.append(H - 1.0); out.append(H - 1.0 + shift)
    src, out = np.array(src), np.array(out)
    keep = np.r_[True, (np.diff(out) > 0) & (np.diff(src) > 0)]
    n_out = int(round(out[-1])) + 1
    return np.interp(np.arange(n_out), out[keep], src[keep]), info


def apply_rows(img: np.ndarray, src_rows: np.ndarray) -> np.ndarray:
    """Resample image rows: output row i comes from source row ``src_rows[i]`` (nearest row for
    bool ink, so strokes keep their width; linear for grey / RGB)."""
    if img.dtype == bool:
        return img[np.clip(np.round(src_rows).astype(int), 0, img.shape[0] - 1)]
    a = np.clip(np.floor(src_rows).astype(int), 0, img.shape[0] - 1); b = np.minimum(a + 1, img.shape[0] - 1)
    w = (src_rows - a).reshape((-1,) + (1,) * (img.ndim - 1))
    return (img[a] * (1 - w) + img[b] * w).round().astype(img.dtype)


# ----------------------------------------------------------------------------- warp + files
def warp(img: np.ndarray, lat: Lattice) -> np.ndarray:
    """Resample a bool, grey or RGB image into the straightened frame (white outside the sheet). Bool
    ink is resampled nearest-pixel: strokes keep their width, so thin lines stay unbroken and the
    digits of a depth number do not grow into one blob (that hid depth labels from the label finder)."""
    if img.dtype == bool:
        return gr.rectify_image(img, lat, lat.shape, order=0)          # outside the sheet: no ink
    if img.ndim == 3:
        return np.stack([gr.rectify_image(img[..., c], lat, lat.shape) for c in range(img.shape[2])], -1)
    return gr.rectify_image(img, lat, lat.shape)


def straighten_file(src, dst, lat: Lattice, even_depth: bool = True, even_info: dict | None = None, rows_out: dict | None = None) -> Path:
    """Write the straightened copy of scan ``src`` to ``dst`` (TIFF; 1-bit scans stay 1-bit).
    ``even_depth``: also space the depth lines evenly (:func:`even_rows_map`; on by default).
    If ``even_info`` is a dict, it is filled with the :func:`even_rows_map` info (or emptied).
    rows_out (a dict) gets the source row of every output row as rows_out["rows"] (None when no row moved)."""
    from PIL import Image
    from pylogdigitizer.scan_io import load_ink, load_rgb, load_scan, copy_dpi
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(src); mode = im.mode       # pixels come from scan_io: the 300 dpi working frame
    info = {}; m = None
    if mode == "1":
        a = warp(load_ink(src), lat)
        if even_depth:
            m, info = even_rows_map(a)
            a = a if m is None else apply_rows(a, m)
        out = Image.fromarray(a == 0).convert("1")
        kw = dict(compression="group4")
    else:
        a = warp(load_scan(src).image if mode == "L" else load_rgb(src), lat)
        if even_depth:
            m, info = even_rows_map((a if a.ndim == 2 else a.mean(-1)) < 128)
            a = a if m is None else apply_rows(a, m)
        out = Image.fromarray(a); kw = dict(compression="tiff_lzw")
    kw.update(copy_dpi(src))
    dst = Path(dst); dst.parent.mkdir(parents=True, exist_ok=True)
    out.save(dst, **kw)
    if even_info is not None:
        even_info.clear(); even_info.update(info)
    if rows_out is not None:
        rows_out["rows"] = m
    return dst


def as_grey(img: np.ndarray) -> np.ndarray:
    """Paper-white grey sheet (ink ~40, paper 255). Bool ink is not left binary, so a later
    area-downsample looks like a scan instead of a field of dots."""
    if img is None:
        return np.full((8, 8), 255, np.uint8)
    if img.ndim == 3:
        img = img.mean(-1)
    if img.dtype == bool:
        return np.where(img, 40, 255).astype(np.uint8)
    g = img.astype(np.uint8)
    if g.dtype != np.uint8:
        g = np.clip(img, 0, 255).astype(np.uint8)
    # TilePyramid mid-levels are already 0 = ink, 255 = paper
    if g.max() <= 1:
        g = np.where(g > 0, 40, 255).astype(np.uint8)
    return g


def preview(img: np.ndarray, lat: Lattice | None = None, height: int = 1600, after: bool = False,
            box: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """Small RGB overview with optional guide grid, area-downsampled from grey (not from bool
    nearest-neighbour). ``box`` = (r0, r1, c0, c1) in the image's own coordinates."""
    import cv2
    g = as_grey(img)
    r0, r1, c0, c1 = box if box is not None else (0, g.shape[0], 0, g.shape[1])
    r0, r1 = int(max(0, r0)), int(min(g.shape[0], r1))
    c0, c1 = int(max(0, c0)), int(min(g.shape[1], c1))
    if r1 <= r0 or c1 <= c0:
        r0, r1, c0, c1 = 0, g.shape[0], 0, g.shape[1]
    crop = g[r0:r1, c0:c1]
    f = height / max(crop.shape[0], 1)
    small = cv2.resize(crop, (max(1, int(round(crop.shape[1] * f))), height), interpolation=cv2.INTER_AREA)
    rgb = np.stack([small] * 3, -1).copy()
    if lat is not None:
        X, Y = (np.broadcast_to(lat.u[None], lat.X.shape), np.broadcast_to(lat.v[:, None], lat.X.shape)) if after else (lat.X, lat.Y)
        col = (16, 140, 230)
        def px(x, y):
            return (int(round((x - c0) * f)), int(round((y - r0) * f)))
        for P in (np.stack([X, Y], -1), np.stack([X, Y], -1).transpose(1, 0, 2)):
            for line in P:
                pts = np.array([px(x, y) for x, y in line], np.int32)
                cv2.polylines(rgb, [pts], False, col, 1, cv2.LINE_AA)
        for x, y in zip(np.ravel(X), np.ravel(Y)):
            cv2.circle(rgb, px(x, y), 3, (230, 80, 20), -1, cv2.LINE_AA)
    return rgb


def preview_sheet(img: np.ndarray, height: int = 1600, box: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """Small grey overview of a bool, grey or RGB sheet, no overlays."""
    return preview(img, lat=None, height=height, box=box)


def found_line_masks(ink: np.ndarray, max_side: int = 2800, length: int = 80, tilt: int = 6):
    """Printed track (vertical-ish) and depth (horizontal-ish) line masks, including a few
    degrees of lean. A very tall sheet is area-downsampled first so this stays cheap."""
    import cv2
    ink = np.asarray(ink)
    if ink.dtype != bool:
        ink = as_grey(ink) < 200
    H, W = ink.shape[:2]
    f = min(1.0, max_side / max(H, W, 1))
    if f < 1:
        small = cv2.resize(ink.astype(np.uint8), (max(1, int(round(W * f))), max(1, int(round(H * f)))),
                           interpolation=cv2.INTER_AREA) > 0
    else:
        small = ink
        f = 1.0
    Lh = max(41, min(length, max(41, small.shape[1] // 6)))
    Lv = max(41, min(length, max(41, small.shape[0] // 6)))
    hm = gr.line_response(small, "h", Lh, tilt=tilt)
    vm = gr.line_response(small, "v", Lv, tilt=tilt)
    return hm, vm, f


def overlay_found_grid(rgb: np.ndarray, hm: np.ndarray, vm: np.ndarray,
                       h_color=(20, 120, 230), v_color=(230, 80, 20), alpha: float = 0.78) -> np.ndarray:
    """Tint depth lines blue and track lines orange on a grey preview. Masks are resized to ``rgb``."""
    import cv2
    rgb = rgb.copy()
    def _t(mask, color):
        if mask is None or not np.any(mask):
            return
        m = mask.astype(np.float32)
        if m.shape != rgb.shape[:2]:
            m = cv2.resize(m, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_AREA)
        a = np.clip(m * alpha, 0, 1)[..., None]
        col = np.array(color, np.float32)
        out = rgb.astype(np.float32)
        rgb[:] = np.clip(out * (1.0 - a) + col * a, 0, 255).astype(np.uint8)
    _t(hm, h_color)
    _t(vm, v_color)
    return rgb


def lattice_slopes(lat: Lattice | None, box: tuple[int, int, int, int] | None = None) -> tuple[float, float]:
    """Typical depth-line slope (dy/dx) and track-line slope (dx/dy) from the control lattice."""
    if lat is None:
        return 0.0, 0.0
    r0, r1 = (box[0], box[1]) if box is not None else (None, None)
    sh, sv = [], []
    for i in range(lat.Y.shape[0]):
        if r0 is not None and not (r0 - 400 <= float(np.mean(lat.Y[i])) <= r1 + 400):
            continue
        dx = float(lat.X[i, -1] - lat.X[i, 0]); dy = float(lat.Y[i, -1] - lat.Y[i, 0])
        if abs(dx) > 10:
            sh.append(dy / dx)
    for j in range(lat.X.shape[1]):
        dy = float(lat.Y[-1, j] - lat.Y[0, j]); dx = float(lat.X[-1, j] - lat.X[0, j])
        if abs(dy) > 10:
            sv.append(dx / dy)
    return (float(np.median(sh)) if sh else 0.0, float(np.median(sv)) if sv else 0.0)


def shear_profile_peaks(ink: np.ndarray, slope: float, axis: str = "h", min_sep: int | None = None,
                        min_frac: float = 0.12) -> np.ndarray:
    """Centres of printed lines after a shear that makes them axis-aligned. ``axis`` 'h' uses
    slope dy/dx (depth lines); 'v' uses slope dx/dy (track lines)."""
    ink = np.asarray(ink, bool)
    H, W = ink.shape
    yy, xx = np.indices((H, W))
    if axis == "h":
        ys = np.clip(np.round(yy + slope * (xx - (W - 1) / 2.0)), 0, H - 1).astype(int)
        sheared = ink[ys, xx]
        use = ink.mean(0) > 0.04
        prof = sheared[:, use].mean(1) if use.any() else sheared.mean(1)
    else:
        xs = np.clip(np.round(xx + slope * (yy - (H - 1) / 2.0)), 0, W - 1).astype(int)
        sheared = ink[yy, xs]
        use = ink.mean(1) > 0.04
        prof = sheared[use, :].mean(0) if use.any() else sheared.mean(0)
    if prof.size < 8 or float(prof.max()) <= 0:
        return np.zeros(0)
    hi = float(np.percentile(prof, 90))
    frac = max(min_frac, 0.45 * hi)
    sep = int(min_sep) if min_sep else max(6, int(round(max(H, W) * 0.004)))
    return gr._peaks(prof, frac, sep)


def found_lines(img: np.ndarray, lat: Lattice | None = None) -> dict:
    """Detected printed grid as line segments in image coordinates.

    Depth lines (blue) use the lattice lean so the tilt is obvious on the raw sheet;
    after a warp they are horizontal. Track lines (orange) follow the same rule and
    are vertical once the sheet is straightened. Drawn in the viewer in screen pixels
    so the overlay stays visible at every zoom.
    """
    ink = as_grey(img) < 200
    H, W = ink.shape
    sh, sv = lattice_slopes(lat, None)
    ys = shear_profile_peaks(ink, sh, "h")
    xs = shear_profile_peaks(ink, sv, "v")
    mid_x, mid_y = (W - 1) / 2.0, (H - 1) / 2.0
    depth, tracks = [], []
    for y in ys:
        y0 = float(y - sh * (0 - mid_x))
        y1 = float(y - sh * ((W - 1) - mid_x))
        depth.append([0.0, y0, float(W - 1), y1])
    for x in xs:
        x0 = float(x - sv * (0 - mid_y))
        x1 = float(x - sv * ((H - 1) - mid_y))
        tracks.append([x0, 0.0, x1, float(H - 1)])
    return {"depth": depth, "tracks": tracks, "size": [int(W), int(H)], "slope": [float(sh), float(sv)]}


def preview_found_grid(img: np.ndarray, height: int = 1600, box: tuple[int, int, int, int] | None = None,
                       lat: Lattice | None = None, nodes: bool = True) -> np.ndarray:
    """Grey scan with the detected printed grid overlaid: depth lines in blue (fitted along the
    measured lean so a tilt is obvious), track lines in orange, and the coarse control lattice
    as a thinner optional layer."""
    import cv2
    g = as_grey(img)
    r0, r1, c0, c1 = box if box is not None else (0, g.shape[0], 0, g.shape[1])
    r0, r1 = int(max(0, r0)), int(min(g.shape[0], r1))
    c0, c1 = int(max(0, c0)), int(min(g.shape[1], c1))
    if r1 <= r0 or c1 <= c0:
        r0, r1, c0, c1 = 0, g.shape[0], 0, g.shape[1]
    crop = g[r0:r1, c0:c1]
    ink = crop < 200
    rgb = preview_sheet(crop, height=height)
    # track lines: morphological response keeps slightly leaning vertical grid lines
    _, vm, _ = found_line_masks(ink)
    rgb = overlay_found_grid(rgb, None, vm)
    # depth lines: fitted along the lattice lean, so they are clean traces (not curve ink)
    sh, _sv = lattice_slopes(lat, (r0, r1, c0, c1))
    ys = shear_profile_peaks(ink, sh, "h")
    f = height / max(ink.shape[0], 1)
    W = ink.shape[1]
    mid = (W - 1) / 2.0
    for y in ys:
        y0 = y - sh * (0 - mid); y1 = y - sh * ((W - 1) - mid)
        cv2.line(rgb, (0, int(round(y0 * f))), (max(0, rgb.shape[1] - 1), int(round(y1 * f))),
                 (20, 120, 230), 1, cv2.LINE_AA)
    if nodes and lat is not None:
        X, Y = lat.X, lat.Y
        def px(x, y):
            return (int(round((x - c0) * f)), int(round((y - r0) * f)))
        for P in (np.stack([X, Y], -1), np.stack([X, Y], -1).transpose(1, 0, 2)):
            for line in P:
                pts = np.array([px(x, y) for x, y in line], np.int32)
                cv2.polylines(rgb, [pts], False, (40, 60, 90), 1, cv2.LINE_AA)
        for x, y in zip(np.ravel(X), np.ravel(Y)):
            cv2.circle(rgb, px(x, y), 2, (230, 80, 20), -1, cv2.LINE_AA)
    return rgb


def side_by_side(before: np.ndarray, after: np.ndarray, gap: int = 12) -> np.ndarray:
    """Two previews next to each other on a white background (same height)."""
    h = max(before.shape[0], after.shape[0])
    out = np.full((h, before.shape[1] + gap + after.shape[1], 3), 255, np.uint8)
    out[:before.shape[0], :before.shape[1]] = before; out[:after.shape[0], before.shape[1] + gap:] = after
    return out



def _smooth1(x: np.ndarray, k: int) -> np.ndarray:
    k = max(3, int(k) | 1)
    return np.convolve(np.asarray(x, float), np.ones(k) / k, mode="same")


def run_body_end(run: dict, slack: int = 24) -> int | None:
    """Last regularly-spaced depth line of a run, so a trailing title block is not included."""
    lines = run.get("lines") or []
    if not lines:
        v = run.get("row1")
        return int(round(float(v))) if v is not None else None
    dst = np.array([float(ln["dst"]) for ln in lines])
    if len(dst) < 6:
        return int(round(dst[-1])) + slack
    dif = np.diff(dst)
    med = float(np.median(dif))
    if med <= 0:
        return int(round(dst[-1])) + slack
    good = np.flatnonzero(dif <= 1.6 * med)
    if len(good) == 0:
        return int(round(dst[-1])) + slack
    return int(round(dst[int(good[-1]) + 1])) + slack


def _main_run(runs):
    """The principal depth-line run (most lines), used when no depth section is known."""
    def _n(r):
        return r.get("n") or len(r.get("lines") or [])
    return max(runs, key=_n)


def ink_cols(ink: np.ndarray, r0: int | None = None, r1: int | None = None, min_frac: float = 0.02,
             pad: int | None = None) -> tuple[int, int]:
    """Tight x-range of the log body, ignoring isolated speckles in the margins."""
    sl = ink if r0 is None else ink[int(r0):int(r1)]
    if sl.size == 0:
        return 0, int(ink.shape[1])
    frac = (as_grey(sl) < 200).mean(0)
    W = int(sl.shape[1])
    nz = frac[frac >= min_frac]
    thr = max(0.06, 0.25 * float(np.median(nz))) if len(nz) else max(min_frac, 0.06)
    on = frac >= thr
    # close small gutters (depth-label column between tracks)
    k = 31
    on = np.convolve(on.astype(np.uint8), np.ones(k), mode="same") >= (k + 1) // 4
    cols = np.flatnonzero(on)
    if len(cols) < 8:
        cols = np.flatnonzero(frac > min_frac)
        if len(cols) < 2:
            return 0, W
    span = int(cols[-1] - cols[0])
    p = pad if pad is not None else max(20, int(0.04 * max(span, 1)))
    return max(0, int(cols[0]) - p), min(W, int(cols[-1]) + p + 1)


def trim_body_end(ink: np.ndarray, r0: int, r1: int) -> int:
    """Pull r1 back if the window runs into a title block or a low-ink gap after the log."""
    r0, r1 = int(r0), int(r1)
    if ink is None or r1 - r0 < 120:
        return r1
    frac = (as_grey(ink[r0:r1]) < 200).mean(1)
    sm = _smooth1(frac, max(21, (r1 - r0) // 40))
    mid = float(np.median(sm[len(sm) // 5: 4 * len(sm) // 5]))
    ok = np.flatnonzero(sm >= max(0.40 * mid, 0.02))
    if len(ok) == 0:
        return r1
    return min(r1, r0 + int(ok[-1]) + 8)



def _evened_move_profile(even_info: dict | None):
    """Evened-row positions and |move_px| for every evened depth line."""
    ys, mv = [], []
    for run in (even_info or {}).get("runs") or []:
        for ln in run.get("lines") or []:
            y = ln.get("dst")
            if y is None:
                y = ln.get("src")
            if y is None:
                continue
            ys.append(float(y))
            mv.append(abs(float(ln.get("move_px") or 0)))
    if not ys:
        return np.zeros(0), np.zeros(0)
    return np.asarray(ys, float), np.asarray(mv, float)


def _window_max_move(ys: np.ndarray, mv: np.ndarray, r0: float, r1: float) -> float:
    if ys.size == 0:
        return 0.0
    mask = (ys >= r0) & (ys <= r1)
    return float(mv[mask].max()) if mask.any() else 0.0


def _best_move_window(ys: np.ndarray, mv: np.ndarray, body0: int, body1: int, win: int):
    """A ``win``-tall window inside the log body with the largest |move_px|.

    On a tie, the window whose midpoint is closer to the peak move is kept.
    """
    if ys.size < 3 or win <= 0 or float(mv.max()) <= 0:
        return None, 0.0
    peak = float(ys[int(np.argmax(mv))])
    step = max(20, int(win // 20))
    start_max = max(body0, body1 - win)
    best_s, best_score = None, -1.0
    for s in range(int(body0), int(start_max) + 1, step):
        e = s + win
        score = _window_max_move(ys, mv, s, e)
        if score > best_score + 1e-6:
            best_score, best_s = score, s
        elif best_s is not None and abs(score - best_score) <= 1e-6:
            mid, mid0 = s + win / 2.0, best_s + win / 2.0
            if abs(mid - peak) < abs(mid0 - peak):
                best_s = s
    if best_s is None:
        return None, 0.0
    return (int(best_s), int(best_s + win)), float(best_score)


def log_window(H: int, W: int, even_info: dict | None = None, px_per_ft: float | None = None,
               section_rows: tuple | list | None = None, target_ft: float = 700,
               ink: np.ndarray | None = None) -> tuple[int, int, int, int]:
    """A zoomed window on the log body, in working (evened) coordinates: (r0, r1, c0, c1).

    The log body is the main depth-line run when ``even_info`` is given, otherwise
    ``section_rows``. The window never expands into a header above that body, even
    when the target height is taller than the log. About ``target_ft`` of depth is
    used when a scale is known and the body is long enough. A short ``section_rows``
    (for example the interval a reference LAS covers) is kept inside the window
    when it fits, and is not treated as the whole body if a longer depth-line run
    is known. When evened-line moves vary along the hole, the window is placed on
    the interval with the largest move if that is clearly worse than the default
    placement (so the lean is easy to see). A trailing title-block or gap is
    trimmed so the view stays on the log.
    """
    H, W = int(H), int(W)
    runs = (even_info or {}).get("runs") or []
    target_px = int(round(float(px_per_ft) * target_ft)) if px_per_ft and px_per_ft > 0 else 0
    if target_px <= 0:
        target_px = max(800, int(0.18 * H))
        if runs:
            run = _main_run(runs)
            sp = float(run.get("spacing") or 0)
            if sp > 8:
                target_px = max(target_px, int(round(sp * 50)))   # ~50 depth-line steps
    target_px = int(np.clip(target_px, 200, max(200, H)))

    # Log body from all depth-line runs (excludes the header). A short section
    # is a placement hint, not the whole body. All runs are included so a more
    # distorted interval on a shorter run can still be chosen.
    if runs:
        ys_body = []
        for run in runs:
            lines = run.get("lines") or []
            if lines:
                ys_body.extend(float(ln["dst"]) for ln in lines if ln.get("dst") is not None)
            else:
                for k in ("row0", "row1"):
                    if run.get(k) is not None:
                        ys_body.append(float(run[k]))
        if ys_body:
            body0 = int(round(min(ys_body)))
            body1 = int(round(max(ys_body))) + 40
        else:
            run = _main_run(runs)
            body0 = int(round(float(run.get("row0") or 0)))
            body1 = int(round(float(run.get("row1") or H)))
        last = max(runs, key=lambda r: float((r.get("row1") or 0)))
        cap = run_body_end(last)
        if cap is not None and body0 < cap < min(H, max(body1, body0 + 1)):
            body1 = cap
        body0, body1 = max(0, body0), min(H, max(body1, body0 + 1))
    elif section_rows is not None:
        body0, body1 = int(section_rows[0]), int(section_rows[1])
        body0, body1 = max(0, body0), min(H, max(body1, body0 + 1))
    else:
        body0, body1 = 0, H
    body0, body1 = int(max(0, body0)), int(min(H, max(body1, body0 + 1)))
    body_span = max(1, body1 - body0)
    win = min(target_px, body_span)

    # Lower end of the body by default; if a working interval is given, end
    # the window there and grow upward to the target, never above body0.
    r1 = body1
    r0 = r1 - win
    if section_rows is not None:
        s0, s1 = int(section_rows[0]), int(section_rows[1])
        s0, s1 = max(body0, s0), min(body1, max(s1, s0 + 1))
        r1 = min(body1, max(s1, body0 + win))
        r0 = r1 - win
        if r0 < body0:
            r0, r1 = body0, min(body1, body0 + win)

    # If one interval is clearly more distorted (larger evened move), zoom there
    # instead. A small difference keeps the default (working interval / lower log).
    ys, mv = _evened_move_profile(even_info)
    if ys.size and float(mv.max()) > 0:
        cur_score = _window_max_move(ys, mv, r0, r1)
        best, best_score = _best_move_window(ys, mv, body0, body1, win)
        if best and best_score >= cur_score * 1.2 and best_score >= cur_score + 2:
            r0, r1 = best[0], best[1]
            if r0 < body0:
                r0, r1 = body0, min(body1, body0 + win)
            if r1 > body1:
                r1, r0 = body1, max(body0, body1 - win)

    r0, r1 = int(max(body0, r0)), int(min(H, max(r1, r0 + 1)))
    if r1 - r0 < 80:
        r0, r1 = body0, body1
    if ink is not None and r1 > r0:
        r1 = trim_body_end(ink, r0, r1)
        need = min(target_px, body_span)
        if r1 - r0 < need:
            r0 = max(body0, r1 - need)
        r0 = int(max(body0, r0)); r1 = int(min(H, max(r1, r0 + 1)))
    if r1 - r0 < 80:
        r0, r1 = body0, body1
    c0, c1 = 0, W
    if ink is not None and r1 > r0:
        c0, c1 = ink_cols(ink, r0, r1)
    return int(r0), int(r1), int(c0), int(c1)


def evened_to_warped_rows(info: dict | None, rows, H_w: int | None = None) -> np.ndarray:
    """Map evened (working) rows to pre-evening (warped) rows using stored :func:`even_rows_map` lines."""
    rows = np.asarray(rows, float)
    pts = []
    for run in (info or {}).get("runs") or []:
        for ln in run.get("lines") or []:
            pts.append((float(ln["dst"]), float(ln["src"])))
    if len(pts) < 2:
        return rows
    dst, src = np.array(sorted(pts)).T
    return np.interp(rows, dst, src)


def raw_box(lat: Lattice, r0: float, r1: float, c0: float, c1: float, pad: int = 40,
            shape: tuple[int, int] | None = None) -> tuple[int, int, int, int]:
    """Axis-aligned box on the raw sheet that covers the rectified window (r0:r1, c0:c1)."""
    uu = np.linspace(c0, c1, 9); vv = np.linspace(r0, r1, 9)
    U, V = np.meshgrid(uu, vv)
    xs, ys = lat.to_sheet(U.ravel(), V.ravel())
    y0, y1 = float(np.nanmin(ys)) - pad, float(np.nanmax(ys)) + pad
    x0, x1 = float(np.nanmin(xs)) - pad, float(np.nanmax(xs)) + pad
    if shape is not None:
        y0, y1 = max(0, y0), min(shape[0], y1)
        x0, x1 = max(0, x0), min(shape[1], x1)
    return int(np.floor(y0)), int(np.ceil(y1)), int(np.floor(x0)), int(np.ceil(x1))



def warped_box(lat: Lattice, r0: float, r1: float, c0: float, c1: float, pad: int = 0,
               shape: tuple[int, int] | None = None) -> tuple[int, int, int, int]:
    """Axis-aligned box in the rectified frame that covers a raw-sheet window."""
    xs = np.linspace(c0, c1, 9); ys = np.linspace(r0, r1, 9)
    X, Y = np.meshgrid(xs, ys)
    uu, vv = lat.to_rectified(X.ravel(), Y.ravel())
    y0, y1 = float(np.nanmin(vv)) - pad, float(np.nanmax(vv)) + pad
    x0, x1 = float(np.nanmin(uu)) - pad, float(np.nanmax(uu)) + pad
    if shape is not None:
        y0, y1 = max(0, y0), min(shape[0], y1)
        x0, x1 = max(0, x0), min(shape[1], x1)
    return int(np.floor(y0)), int(np.ceil(y1)), int(np.floor(x0)), int(np.ceil(x1))


def preview_warped(ink: np.ndarray, lat: Lattice, height: int = 1600,
                   box: tuple[int, int, int, int] | None = None, guides: bool = False,
                   found_grid: bool = False) -> np.ndarray:
    """Warp-only stage (no depth-spacing evening): grey area-downsample, then a linear warp of
    that window. ``box`` is in rectified (warped) coordinates. ``found_grid`` overlays the
    detected printed lines (now vertical and horizontal) in the same colours as grid found."""
    g = as_grey(ink)
    H, W = lat.shape
    if box is None:
        box = (0, H, 0, W)
    r0, r1, c0, c1 = [int(v) for v in box]
    r0, r1 = max(0, r0), min(H, r1)
    c0, c1 = max(0, c0), min(W, c1)
    if r1 <= r0 or c1 <= c0:
        r0, r1, c0, c1 = 0, H, 0, W
    warped = gr.rectify_image(g, lat, out_shape=(H, W), window=(r0, r1, c0, c1), order=1)
    if guides:
        sub = Lattice(lat.X, lat.Y, lat.u - c0, lat.v - r0, warped.shape)
        return preview(warped, sub, height=height, after=True)
    if found_grid:
        return preview_found_grid(warped, height=height, lat=None, nodes=False)
    return preview_sheet(warped, height=height)


def preview_evened(img: np.ndarray, info: dict | None, height: int = 1600,
                   box: tuple[int, int, int, int] | None = None, min_move_px: float = 3.0) -> np.ndarray:
    """Even-spacing stage: mark only depth lines that moved more than ``min_move_px``, coloured
    by how far they moved, plus a small legend. The log itself stays readable."""
    import cv2
    rgb = preview_sheet(img, height, box=box)
    H = img.shape[0] if img is not None else 1
    r0, c0 = (box[0], box[2]) if box is not None else (0, 0)
    crop_h = (box[1] - box[0]) if box is not None else H
    f = height / max(crop_h, 1)
    info = info or {}
    max_m = float(info.get("max_move_px") or 0)
    marked = []
    for run in info.get("runs") or []:
        for ln in run.get("lines") or []:
            move = float(ln.get("move_px") or 0)
            if abs(move) < min_move_px:
                continue
            y = float(ln["dst"])
            if box is not None and not (box[0] <= y < box[1]):
                continue
            marked.append((y, move))
    # short ticks in a white gutter so they never cover the log or form a solid bar
    tick_w = 16
    gutter = 22
    wide = np.full((rgb.shape[0], rgb.shape[1] + gutter, 3), 255, np.uint8)
    wide[:, gutter:] = rgb
    rgb = wide
    for y, move in marked:
        yi = int(np.clip(round((y - r0) * f), 0, rgb.shape[0] - 1))
        t = min(1.0, abs(move) / max(max_m, min_move_px, 1.0))
        col = (int(16 + 200 * t), int(140 - 80 * t), int(230 - 190 * t))
        cv2.line(rgb, (0, yi), (tick_w, yi), col, 1, cv2.LINE_AA)
    if max_m or marked:
        # small legend, top-left; shrink if the preview is narrower than the card
        x0, y0 = 4, 8
        lw = min(168, max(40, rgb.shape[1] - x0 - 2))
        lh = min(46, max(20, rgb.shape[0] - y0 - 2))
        overlay = rgb[y0:y0 + lh, x0:x0 + lw]
        card = np.full((overlay.shape[0], overlay.shape[1], 3), 255, np.uint8)
        cv2.addWeighted(card, 0.82, overlay, 0.18, 0, card)
        rgb[y0:y0 + lh, x0:x0 + lw] = card
        bar_w = max(8, lw - 16)
        bar_h = 8 if lh >= 36 else max(3, lh // 5)
        for i in range(bar_w):
            t = i / max(bar_w - 1, 1)
            col = (int(16 + 200 * t), int(140 - 80 * t), int(230 - 190 * t))
            cv2.line(rgb, (x0 + 6 + i, y0 + 8), (x0 + 6 + i, y0 + 8 + bar_h), col, 1)
        if lh >= 32:
            label = f"move {min_move_px:g}–{max_m:g} px" if max_m else f"move ≥ {min_move_px:g} px"
            scale = 0.42 if lw >= 140 else 0.32
            cv2.putText(rgb, label, (x0 + 6, y0 + lh - 8), cv2.FONT_HERSHEY_SIMPLEX, scale, (200, 60, 20), 1, cv2.LINE_AA)
    return rgb
