# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""curve_tracing: follow one curve through a track.

1. ``build_cost``: thick-stroke ink -> cost 0, paper -> 1, detected grid lines -> neutral (so the
   path neither follows nor avoids them); block-min downsampling for speed.
2. ``build_ml_cost``: optional 2D U-Net cost-map refinement (`cost_mode="ml"` or `"blend"`) that
   penalizes non-target distractor ink (such as stationary Caliper / Bit Size / SP curves) on
   multi-curve tracks while keeping the same dynamic-programming tracer.
3. ``trace``: dynamic programming, one column per row. Step cost =
   cost[y, x] + smooth*|dx| + seg_weight * mean(min(cost[y], cost[y-1])[span(px..x)]): a big horizontal jump is
   cheap only if ink connects it (horizontal excursions of the curve), so the path does not hop
   between curves. Anchors pin the path to user points (rows) within ``anchor_tol`` columns.
Backends: Rust ``curve_tracing_rs`` (built by maturin) > numba (only if installed and Rust is missing) > NumPy reference.
"""
from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np

try:
    try:
        from pylogdigitizer import curve_tracing_rs as _rs  # type: ignore[attr-defined]
    except ImportError:
        import curve_tracing_rs as _rs  # maturin wheel installs a top-level module
    HAVE_RUST = hasattr(_rs, "trace_dp_lab")
except ImportError:
    _rs, HAVE_RUST = None, False

numba, HAVE_NUMBA = None, False
if not HAVE_RUST:   # numba is not a dependency: only an optional fallback when the Rust build is missing
    try:
        import numba
        HAVE_NUMBA = True
    except ImportError:
        pass


if not HAVE_RUST:
    import warnings
    warnings.warn("pyLogDigitizer: the compiled Rust tracer is missing, so tracing uses the "
                  + ("numba" if HAVE_NUMBA else "pure-Python (much slower)") + " fallback. "
                  "Install a built wheel (pip install .) or run `maturin develop --release` in the project folder.",
                  RuntimeWarning, stacklevel=2)


def backend() -> str:
    return "rust" if HAVE_RUST else ("numba" if HAVE_NUMBA else "python")


def cost_from_ink(binary_ink: np.ndarray) -> np.ndarray:
    """Ink mask (True=ink) -> float cost (0 on ink, 1 off ink)."""
    return np.where(binary_ink, 0.0, 1.0).astype(np.float64)


def build_cost(track_ink: np.ndarray, grid_cols: list[tuple[int, int]] | None = None,
               grid_rows_mask: np.ndarray | None = None, min_width: int = 3, neutral: float = 0.6, line_neutral: float = 0.85,
               fy: int = 3, fx: int = 2, line_frac: float = 0.6, min_area: int = 0,
               straight_len: int = 0, return_labels: bool = False, line_row_cost: float = 0.8,
               center_weight: float = 0.0, edge_curve: bool = False):
    """Cost image for a track window (rows x cols), downsampled by (fy, fx).

    - ink thinner than ``min_width`` (thin grid lines, specks) is dropped (morphological opening);
    - components smaller than ``min_area`` px are dropped (isolated dots, text specks);
    - horizontal grid lines (rows with >= ``line_frac`` ink, or ``grid_rows_mask``), the
      ``grid_cols`` column ranges and perfectly vertical runs longer than ``straight_len`` px
      (heavy grid lines, flat curves such as an in-gauge caliper) become ``neutral``, so the path
      can cross them but is not attracted to them.
    ``edge_curve``: the track border lines are already erased (straightened scan), so a vertical run
    touching a track edge is a curve pressed against the edge and stays curve ink.
    Masks are applied after downsampling so that neutral areas survive the block reduction.
    With ``return_labels`` also returns stroke component ids per cell (curve-identity term).
    """
    from pylogdigitizer.scan_cleanup import thick_strokes, line_masks
    if min_width == 0:   # thin-curve mode: remove long straight grid lines instead of opening
        hm, vm = line_masks(track_ink, max(61, track_ink.shape[1] // 4))
        thick = track_ink & ~hm & ~vm
    else:
        thick = thick_strokes(track_ink, min_width) if min_width > 1 else track_ink
    if grid_rows_mask is None:
        grid_rows_mask = track_ink.mean(axis=1) >= line_frac
    heavy = thick.mean(axis=1) >= line_frac
    from pylogdigitizer.separation import hline_bands, band_rows_mask
    band_rows = band_rows_mask(len(track_ink), hline_bands(track_ink, line_frac))
    rows_all = grid_rows_mask | heavy | band_rows
    # curve ink: grid-row bands removed and bridged where a stroke continues above and below
    curve = bridge_rows(thick, rows_all)
    if min_area:
        curve = remove_small_components(curve, min_area)
    line_ink = thick & rows_all[:, None] & ~curve
    h, w = thick.shape
    h2, w2 = h // fy, w // fx
    ds = lambda m: m[:h2 * fy, :w2 * fx].reshape(h2, fy, w2, fx).any(axis=(1, 3))
    ink = ds(curve)
    cost = np.where(ink, 0.0, 1.0)
    if center_weight > 0:
        # thick strokes: prefer the stroke centreline over its edges (no edge hugging / stair steps)
        off = run_offcentre(curve)
        blk = off[:h2 * fy, :w2 * fx].reshape(h2, fy, w2, fx).min(axis=(1, 3))
        cost = np.where(ink, center_weight * np.clip(blk, 0, 1), cost)
    cost[ds(line_ink) & ~ink] = line_row_cost
    # inside a line band every non-curve cell costs the same: the path bridges the band straight
    # instead of following the (thick) line sideways
    rb = band_rows[:h2 * fy].reshape(h2, fy).any(axis=1)
    cost[rb[:, None] & ~ink] = line_row_cost
    thick = curve
    if straight_len:
        import cv2
        L = max(3, straight_len // fy)
        wide = cv2.dilate(ink.astype(np.uint8), np.ones((1, 3), np.uint8))   # tolerate 1-col jitter
        vr = cv2.morphologyEx(wide, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, L)))
        vr = cv2.dilate(vr, np.ones((1, 5), np.uint8)).astype(bool)
        if edge_curve:
            n_v, lab_v = cv2.connectedComponents(vr.astype(np.uint8))
            at_edge = np.unique(np.r_[lab_v[:, 0], lab_v[:, -1]])
            vr &= ~np.isin(lab_v, at_edge[at_edge > 0])
        cost[vr & ink] = line_neutral
    for x0, x1 in grid_cols or []:
        a, b = max(0, x0 // fx), min(w2, -(-x1 // fx))
        sl = cost[:, a:b]
        sl[sl == 0.0] = line_neutral
    if not return_labels:
        return cost
    lab = stroke_labels(thick, fy, fx)
    lab[cost != 0.0] = 0      # only real curve ink carries an identity
    return cost, lab


def build_ml_cost(
    cost: np.ndarray,
    prob_map: np.ndarray,
    v61: np.ndarray | None = None,
    rel_x: np.ndarray | None = None,
    mode: str = "blend",
    ml_weight: float = 0.15,
    caliper_weight: float = 0.55,
) -> np.ndarray:
    """Combine conventional DP cost matrix with 2D U-Net curve probability map.

    On curve ink cells (`cost == 0.0`), computes row-normalized disfavor from `prob_map`
    so the highest-probability curve on each row remains near 0.0 while competing
    distractor curves pay a soft penalty (capped at 0.48 so ink continuity holds).
    """
    if mode == "conventional":
        return np.asarray(cost, dtype=np.float64)
    if mode not in ("ml", "blend"):
        raise ValueError(f"Unsupported cost_mode={mode!r}; expected 'conventional', 'ml', or 'blend'")

    c0 = cost == 0.0
    prob = np.asarray(prob_map, dtype=np.float64)
    p_max = np.where(c0, prob, -1.0).max(axis=1, keepdims=True)
    p_min = np.where(c0, prob, 2.0).min(axis=1, keepdims=True)
    disfavor = np.where(
        c0 & (p_max > p_min + 0.01),
        np.clip((p_max - prob) / np.maximum(p_max - p_min, 0.05), 0.0, 1.0),
        0.0,
    )
    pen = float(ml_weight) * disfavor
    if v61 is not None and rel_x is not None and caliper_weight > 0.0:
        stat_cal = (v61 > 0.30) & (rel_x < 0.46) & (disfavor > 0.25)
        pen = pen + np.where(stat_cal, float(caliper_weight) * disfavor, 0.0)
    if mode == "ml":
        pen = pen + 0.05 * (1.0 - np.clip(prob / np.maximum(p_max, 0.05), 0.0, 1.0))
    pen = np.clip(pen, 0.0, 0.48)
    return np.where(c0, pen, cost).astype(np.float64)


def ml_available() -> bool:
    """True if the optional torch package is installed (the ML cost map needs it)."""
    import importlib.util
    return importlib.util.find_spec("torch") is not None


def ml_fallback(cost_mode: str, ml_model: Any = None) -> str:
    """Return ``cost_mode``, or ``"conventional"`` (with a warning) when torch or a model checkpoint is missing."""
    if cost_mode == "conventional":
        return cost_mode
    import warnings
    if not ml_available():
        warnings.warn(f"cost_mode={cost_mode!r} needs torch (pip install torch); using the conventional cost map",
                      RuntimeWarning, stacklevel=3)
        return "conventional"
    try:
        _resolve_default_ml_model(ml_model)
    except FileNotFoundError as e:
        warnings.warn(f"{e} Using the conventional cost map.", RuntimeWarning, stacklevel=3)
        return "conventional"
    return cost_mode


def _resolve_default_ml_model(ml_model: Any) -> Any:
    if ml_model is not None:
        return ml_model
    repo_root = Path(__file__).resolve().parents[2]
    for cand in (
        Path("models/kansas_gr_unet.pt"),
        Path("models/kansas_kgs/unet.pt"),
        repo_root / "models" / "kansas_gr_unet.pt",
        repo_root / "models" / "kansas_kgs" / "unet.pt",
    ):
        if cand.exists():
            return cand
    raise FileNotFoundError(
        "No ML model checkpoint found at models/kansas_gr_unet.pt; pass ml_model=... or train one first."
    )


def stroke_widths(panel: np.ndarray, sample_rows: int = 6000) -> tuple[float, float]:
    """(curve stroke width, vertical grid-line width) in px, estimated on a sample of the panel.
    Curve width = median over non-grid ink of min(horizontal run, vertical run) through the pixel."""
    from pylogdigitizer import track_grid_detection as tgd
    from pylogdigitizer.scan_cleanup import line_masks
    s = panel[len(panel) // 3: len(panel) // 3 + sample_rows]
    if s.shape[0] < 100:
        s = panel
    vl = tgd.vertical_lines(s, 0.5)
    gw = float(np.median([l["x1"] - l["x0"] + 1 for l in vl])) if vl else 1.0
    hm, vm = line_masks(s, max(61, s.shape[1] // 4))
    ink = s & ~hm & ~vm
    def runs(a):
        d = np.diff(np.c_[np.zeros((a.shape[0], 1), np.int8), a.astype(np.int8), np.zeros((a.shape[0], 1), np.int8)], axis=1)
        st = np.argwhere(d == 1); en = np.argwhere(d == -1)
        out = np.zeros(a.shape, np.int32)
        for (r, a0), (_, a1) in zip(st, en):
            out[r, a0:a1] = a1 - a0
        return out
    hr = runs(ink); vr = runs(ink.T).T
    w = np.minimum(hr, vr)[ink]
    return (float(np.median(w)) if w.size else 0.0), gw


def stroke_labels(thick: np.ndarray, fy: int, fx: int, chunk: int = 20000) -> np.ndarray:
    """Connected-component id of the ink in each (fy x fx) cell (max id in the cell), computed in
    row chunks (ids made unique across chunks). 0 = no ink."""
    import cv2
    h, w = thick.shape
    h2, w2 = h // fy, w // fx
    out = np.zeros((h2, w2), np.int32)
    off = 0
    step = (chunk // fy) * fy
    for s in range(0, h2 * fy, step):
        e = min(h2 * fy, s + step)
        n, lab = cv2.connectedComponents(thick[s:e, :w2 * fx].astype(np.uint8), connectivity=8)
        lab = lab.astype(np.int32)
        lab[lab > 0] += off
        off += n
        out[s // fy:e // fy] = lab.reshape((e - s) // fy, fy, w2, fx).max(axis=(1, 3))
    return out


def run_offcentre(ink: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """Per ink pixel, how far it sits from the centre of its horizontal run: 0 at the centre,
    1 at the run ends (paper: 1). Thin runs (<= 3 px) are all 0."""
    h, w = ink.shape
    out = np.ones((h, w), np.float32)
    idx = np.arange(w)[None, :]
    for y0 in range(0, h, chunk):
        m = ink[y0:y0 + chunk]
        if not m.any():
            continue
        # start / end column of the run each pixel belongs to
        st = np.where(~m, idx + 1, 0); st = np.maximum.accumulate(st, axis=1)
        en = np.where(~m, idx - 1, w - 1)[:, ::-1]; en = np.minimum.accumulate(en, axis=1)[:, ::-1]
        half = (en - st) / 2.0
        c = (st + en) / 2.0
        o = np.where(half > 1.5, np.abs(idx - c) / np.maximum(half, 1e-6), 0.0)
        out[y0:y0 + chunk] = np.where(m, o, 1.0)
    return out


def bridge_rows(ink: np.ndarray, rows_mask: np.ndarray, max_band: int = 40) -> np.ndarray:
    """Remove the ink of full-width line rows (``rows_mask``) and reconnect strokes across each
    removed band: a pixel in the band is set if there is ink directly above and below the band
    (within 2 px). A solid curve crossing grid lines stays one component; dots/dashes of a
    dotted curve are not joined (their gaps are not at grid lines)."""
    out = ink & ~rows_mask[:, None]
    idx = np.flatnonzero(rows_mask)
    if not len(idx):
        return out
    bands = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    h = ink.shape[0]
    for b in bands:
        a, e = b[0], b[-1] + 1
        if e - a > max_band:
            continue
        up = out[max(0, a - 2):a].any(axis=0) if a > 0 else np.zeros(ink.shape[1], bool)
        dn = out[e:min(h, e + 2)].any(axis=0) if e < h else np.zeros(ink.shape[1], bool)
        if e - a > 9:   # thick band: a steep stroke may shift sideways while crossing it
            import cv2
            k = np.ones((1, 2 * ((e - a) // 2) + 1), np.uint8)
            both = cv2.dilate(up.astype(np.uint8)[None], k)[0].astype(bool) & cv2.dilate(dn.astype(np.uint8)[None], k)[0].astype(bool)
            out[a:e] |= (both & (up | dn))[None, :]
        else:
            out[a:e] |= (up & dn)[None, :]
    return out


def remove_small_components(mask: np.ndarray, min_area: int, chunk: int = 20000) -> np.ndarray:
    """Drop connected components smaller than ``min_area`` px (dots/dashes of dotted curves,
    specks). Processed in overlapping row chunks to bound memory."""
    import cv2
    out = np.zeros_like(mask)
    h = mask.shape[0]
    ov = 200
    for s in range(0, h, chunk):
        a, b = max(0, s - ov), min(h, s + chunk + ov)
        n, lab, st, _ = cv2.connectedComponentsWithStats(mask[a:b].astype(np.uint8), 8)
        keep = st[:, cv2.CC_STAT_AREA] >= min_area
        keep[0] = False
        part = keep[lab]
        out[s:min(h, s + chunk)] = part[s - a:s - a + min(chunk, h - s)]
    return out


def _apply_anchors(cost: np.ndarray, anchors, tol: int) -> np.ndarray:
    if not anchors:
        return cost
    c = cost.copy()
    w = c.shape[1]
    for r, x in anchors:
        r, x = int(round(r)), int(round(x))
        if 0 <= r < c.shape[0]:
            band = np.full(w, 1e6)
            band[max(0, x - tol):min(w, x + tol + 1)] = 0
            c[r] = c[r] + band
    return c


def trace_dp_python(cost: np.ndarray, max_step: int = 3, smooth: float = 0.1, seg_weight: float = 0.0,
                    labels: np.ndarray | None = None, switch_cost: float = 0.0, paper_jump: float = 0.0,
                    paper_free: int = 0) -> np.ndarray:
    """Reference NumPy DP (slow; for tests). Same objective as the compiled backends.

    Curve identity: with ``labels`` (stroke component id per cell, 0 = no ink), entering a cell
    whose id differs from the previous cell's id costs ``switch_cost`` - following one
    continuous stroke is free, hopping between dashes/dots of another curve is not.
    ``paper_jump``: a sideways move costs that much per blank-paper cell it passes over (cost >= 0.99
    on both rows, end cells not counted) beyond the first ``paper_free``: hopping over paper to
    another curve is dear, moving along ink is not."""
    h, w = cost.shape
    lab = labels if labels is not None else np.zeros((h, w), np.int32)
    both = np.minimum(cost, np.r_[cost[:1], cost[:-1]])  # span on row y or y-1 (diagonal strokes)
    pref = np.c_[np.zeros(h), np.cumsum(both, axis=1)]
    ppr = np.c_[np.zeros(h), np.cumsum(both >= 0.99, axis=1)]
    acc = cost[0].astype(np.float64).copy()
    back = np.zeros((h, w), dtype=np.int32)
    xs = np.arange(w)
    for y in range(1, h):
        best = np.full(w, np.inf); arg = np.zeros(w, dtype=np.int32)
        for dx in range(-max_step, max_step + 1):
            px = xs - dx
            ok = (px >= 0) & (px < w)
            c = np.full(w, np.inf)
            lo = np.minimum(px[ok], xs[ok]); hi = np.maximum(px[ok], xs[ok])
            seg = (pref[y, hi + 1] - pref[y, lo]) / (hi - lo + 1)
            c[ok] = acc[px[ok]] + smooth * abs(dx) + seg_weight * seg * (abs(dx) > 0)
            if paper_jump and abs(dx) > 1:
                n = ppr[y, hi] - ppr[y, lo + 1]               # paper cells strictly between
                c[ok] += paper_jump * np.maximum(n - paper_free, 0)
            if switch_cost:
                lx = lab[y, xs[ok]]
                c[ok] += switch_cost * ((lx > 0) & (lx != lab[y - 1, px[ok]]))
            m = c < best; best[m] = c[m]; arg[m] = px[m]
        acc = best + cost[y]; back[y] = arg
    path = np.zeros(h, dtype=np.int32); path[-1] = int(np.argmin(acc))
    for y in range(h - 1, 0, -1):
        path[y - 1] = back[y, path[y]]
    return path


if HAVE_NUMBA:
    @numba.njit(cache=True)
    def _dp_numba(cost, max_step, smooth, seg_weight, labels, switch_cost, paper_jump, paper_free):  # pragma: no cover - compiled
        h, w = cost.shape
        pref = np.zeros(w + 1); ppr = np.zeros(w + 1)
        acc = cost[0].copy()
        nxt = np.empty(w)
        back = np.zeros((h, w), dtype=np.int32)
        for y in range(1, h):
            pref[0] = 0.0
            for x in range(w):
                m_ = min(cost[y, x], cost[y - 1, x])
                pref[x + 1] = pref[x] + m_
                ppr[x + 1] = ppr[x] + (1.0 if m_ >= 0.99 else 0.0)
            for x in range(w):
                best = np.inf; arg = x
                lo = max(0, x - max_step); hi = min(w - 1, x + max_step)
                for px in range(lo, hi + 1):
                    d = abs(x - px)
                    v = acc[px] + smooth * d
                    if d > 0:
                        a = min(px, x); b = max(px, x)
                        v += seg_weight * (pref[b + 1] - pref[a]) / (b - a + 1)
                        if paper_jump != 0.0 and d > 1:
                            n_ = ppr[b] - ppr[a + 1]
                            if n_ > paper_free:
                                v += paper_jump * (n_ - paper_free)
                    if switch_cost != 0.0 and labels[y, x] > 0 and labels[y, x] != labels[y - 1, px]:
                        v += switch_cost
                    if v < best:
                        best = v; arg = px
                nxt[x] = best + cost[y, x]; back[y, x] = arg
            for x in range(w):
                acc[x] = nxt[x]
        path = np.zeros(h, dtype=np.int32)
        bx = 0
        for x in range(w):
            if acc[x] < acc[bx]:
                bx = x
        path[h - 1] = bx
        for y in range(h - 1, 0, -1):
            path[y - 1] = back[y, path[y]]
        return path


def trace(cost: np.ndarray, max_step: int = 3, smooth: float = 0.1, seg_weight: float = 0.0,
          anchors: list[tuple[int, int]] | None = None, anchor_tol: int = 2, use: str | None = None,
          labels: np.ndarray | None = None, switch_cost: float = 0.0, paper_jump: float = 0.0,
          paper_free: int = 0) -> np.ndarray:
    """Best path (column per row) through ``cost``. ``use`` forces 'rust'|'numba'|'python'.
    ``labels``/``switch_cost``: curve-identity term; ``paper_jump``/``paper_free``: cost of hopping
    over blank paper (see :func:`trace_dp_python`)."""
    c = np.ascontiguousarray(_apply_anchors(np.asarray(cost, np.float64), anchors, anchor_tol))
    lab = np.ascontiguousarray(labels if labels is not None else np.zeros(c.shape, np.int32), dtype=np.int32)
    use = use or backend()
    if use == "rust" and HAVE_RUST and hasattr(_rs, "trace_dp_lab"):
        if not paper_jump:
            return np.asarray(_rs.trace_dp_lab(c, lab, int(max_step), float(smooth), float(seg_weight), float(switch_cost)))
        try:
            return np.asarray(_rs.trace_dp_lab(c, lab, int(max_step), float(smooth), float(seg_weight), float(switch_cost),
                                               float(paper_jump), int(paper_free)))
        except TypeError:          # an older build without the paper term
            pass
    if use in ("rust", "numba") and HAVE_NUMBA:
        return _dp_numba(c, int(max_step), float(smooth), float(seg_weight), lab, float(switch_cost),
                         float(paper_jump), int(paper_free))
    return trace_dp_python(c, max_step, smooth, seg_weight, lab, switch_cost, paper_jump, paper_free)


def confidence(cost: np.ndarray, path: np.ndarray, window: int = 15) -> np.ndarray:
    """Per-row confidence in [0, 1]: running mean of (1 - cost) along the path (1 = on ink)."""
    v = 1.0 - cost[np.arange(len(path)), path]
    k = np.ones(window) / window
    return np.clip(np.convolve(v, k, mode="same"), 0, 1)


def low_confidence_intervals(conf: np.ndarray, threshold: float = 0.5, min_len: int = 5) -> list[tuple[int, int]]:
    """Row intervals where confidence < threshold (for the review queue)."""
    m = conf < threshold
    e = np.flatnonzero(np.diff(np.r_[0, m.astype(np.int8), 0]))
    return [(int(a), int(b)) for a, b in zip(e[::2], e[1::2]) if b - a >= min_len]


def _style_mask(clean: np.ndarray, name: str):
    """Ink of the line style ``name`` in a grid-free panel (grown 2 px), or None when absent."""
    import cv2
    from pylogdigitizer.line_styles import track_styles
    idx, styles = track_styles(clean, min_coverage=0.1)
    names = [st["name"] for st in styles]
    k = names.index(name) if name in names else next(
        (i for i, n in enumerate(names) if n.split(" ")[0] == name.split(" ")[0]), None)
    if k is None:
        return None
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    return cv2.dilate((idx == k + 1).astype(np.uint8), cross, iterations=2).astype(bool)


def _drop_border_strips(ink: np.ndarray, solid: float = 0.9, ragged: float = 0.3, pad: int = 3) -> np.ndarray:
    """A panel cut a little wide keeps the track's heavy border line (a column inked over the whole
    section) and its ragged inner edge; the tracer must not ride it. From each edge that starts with
    such a column, erase the columns that stay mostly ink (>= ``ragged``), plus ``pad`` px."""
    sh = ink.mean(axis=0); w = len(sh); out = ink
    for right in (False, True):
        s = sh[::-1] if right else sh
        if not len(s) or s[0] < solid:
            continue
        k = 0
        while k < w // 4 and s[k] >= ragged:
            k += 1
        k = min(w // 4, k + pad)
        out = out.copy()
        if right:
            out[:, w - k:] = False
        else:
            out[:, :k] = False
    return out


def trace_track(panel: np.ndarray, row0: int = 0, fy: int | None = None, fx: int = 2, max_step: int | None = None,
                smooth: float = 0.02, seg_weight: float = 3.0, min_width: int | None = None, min_area: int = 400,
                straight_len: int = 121, anchors_px: list[tuple[float, float]] | None = None,
                exclude_cols: list[tuple[int, int]] | None = None, offscale_cost: float | None = 0.8,
                grid_frac: float = 0.5, grid_pad: int = 2, px_per_ft: float | None = None,
                switch_cost: float = 0.5, edge_frac: float = 0.02, use: str | None = None,
                cost_mode: str = "conventional", ml_model: Any = None, ml_weight: float = 0.15,
                caliper_weight: float = 0.55, prob_map: np.ndarray | None = None, mask_other: bool = False,
                seg: bool | str = False, seg_mix: float = 0.5, avoid_paths: list | None = None,
                avoid_band: int = 3, avoid_cost: float = 0.6, grid_veto: bool | float = False,
                line_neutral: float = 0.85, center_weight: float = 0.0, grid_removed: bool | str = False,
                line_frac: float = 0.6, centreline: bool = True, prefer: np.ndarray | None = None,
                prefer_cost: float = 0.5,
                prefer_style: str | None = None, use_style: bool = True,
                legend: list | None = None, rgb: np.ndarray | None = None,
                wrap: str | None = None, wrap_cost: float = 0.08,
                keep_along_lines: bool = False, paper_jump: float = 0.0, paper_free_frac: float = 0.01,
                paper_gap_frac: float = 0.0, bounds: tuple | None = None, bound_tol: float = 6.0,
                avoid_mask: np.ndarray | None = None, reseed_edge_wraps: bool = True) -> dict:
    """Trace the dominant continuous thick curve in a rectified track panel.

    Supports ``cost_mode="conventional" | "ml" | "blend"``. When ``cost_mode`` is ``"ml"`` or
    ``"blend"``, evaluates ``CurveUNet`` (via ``ml_model`` or ``models/kansas_gr_unet.pt``)
    to disfavor competing curves (such as Caliper/SP) before running the DP tracer.
    ``mask_other``: drop text / stamps / handwriting (separation.other_mask) before tracing.
    ``seg``: True (bundled model) or a path to an ONNX segmentation model (segmentation.Segmenter);
    the cost becomes (1 - seg_mix) * conventional + seg_mix * (1 - P(curve)).
    ``grid_veto``: True (or a threshold, default 0.5) - cells the segmentation model labels grid
    (P(grid) >= threshold and P(curve) < 0.3) cost 0.97: still crossable, never followed (thick
    reference / grid lines the rules keep as curve ink).
    ``line_neutral``: cost of straight vertical runs and grid columns (crossed, not followed).
    ``center_weight``: extra cost at the edges of thick strokes (0 = off), so the path follows the
    stroke centreline instead of hugging one edge.
    ``line_frac``: a row counts as a horizontal grid / depth line when at least this share of the track
    is ink. Clean digital plots draw every grid line across the full track, so the colour preset uses
    0.9: a thick curve excursion running most of the way to the edge (an off-scale spike) then stays
    curve ink instead of being taken for a line band and cut across.
    ``centreline`` (default True): x follows the ink centre and gaps are joined straight
    (:func:`ink_centreline`); False gives the raw DP cell centres (the 0.2.x output). Stored in
    ``T["params"]`` so assisted re-traces use the same setting.
    ``prefer``: optional boolean mask (panel shape) of the ink of one line style. Other ink then costs
    ``prefer_cost`` more: still usable where the style's own ink breaks, but the path stays on the
    style where it can (a soft line-style choice instead of a separate working image).
    ``prefer_style``: a line-style name ("dotted thin", ...): ``prefer`` becomes that style's ink, found
    on the grid-free panel (:func:`line_styles.track_styles`; same pattern if the exact name is absent).
    ``use_style`` (default on): soft style evidence on ink objects in :func:`follow_ink`, from header
    ``legend`` swatches when given, else body clustering; a single-curve track (one style) skips.
    ``grid_removed``: trace on :func:`separation.remove_grid` ink (grid lattice, depth-line bands and
    thick reference lines erased, curve gaps at crossings bridged); grid columns and the grid veto
    are then not needed. The cleaned panel is returned as ``T["traced_panel"]``. ``"straight"``: for a
    straightened black-and-white scan, :func:`separation.remove_straight_grid` instead (grid lines are
    exact rows / columns there).
    ``wrap``: "right" / "left" = the edge a curve can leave through and wrap around (re-enter at the
    other edge, drawn on the backup scale). The tracer then sees the track continued by a copy of
    itself one width further out, ``wrap_cost`` dearer, so it can follow the curve over the edge onto
    its wrapped part. ``T["x"]`` stays the position on the paper; ``T["wrapped"]`` marks the rows on
    the wrapped part and ``T["x_unwrapped"]`` is the continuous position (beyond the track there).
    ``reseed_edge_wraps`` (default on): if the path sits near a track edge and a strong curve
    stroke appears at the opposite edge within a short depth window, re-seed on that stroke and
    keep wrap state until that stroke ends. Pass ``False`` to turn it off.
    With ``grid_removed="straight"`` a last pass at 1 px follows the ink (:func:`refine_trace`: tips
    kept, "no curve here" stretches null in ``T["null"]``); ``keep_along_lines`` also keeps curve
    ink lying along depth lines (off by default: it can join two curves of one track).
    ``paper_jump``: cost per blank-paper cell a sideways move passes over (beyond ``paper_free_frac``
    of the track width; 0 = off): with several curves in a track, a curve then stays on its own line
    instead of hopping over paper to the other line where that one looks more like its style.
    ``paper_gap_frac``: with ``paper_jump``, short gaps along a line (dashes, dots; up to this fraction
    of the track width) are not counted as paper (used when following a line already found).
    ``bounds``: (left x, right x) per trace row in panel pixels (NaN = no bound): the trace stays
    between them (within ``bound_tol``), so it does not cross a neighbouring curve.
    ``avoid_mask``: panel pixels already taken by another curve's line; they cost ``avoid_cost``.
    """
    from pylogdigitizer import track_grid_detection as tgd
    from pylogdigitizer.separation import remove_straight_grid
    if center_weight >= 0.5:
        # stroke edges would then cost >= 0.5 and stop counting as ink in the centreline step
        raise ValueError(f"center_weight must be below 0.5 (got {center_weight})")
    if mask_other:
        from pylogdigitizer import separation
        panel = separation.curve_layer(panel)
    if fy is None:
        fy = int(np.clip(round(px_per_ft * 0.2), 1, 4)) if px_per_ft else 3
    if max_step is None:
        max_step = max(5, panel.shape[1] // (2 * fx))
    if min_width is None:
        # opening width 3 suits most prints; a hairline curve (1-2 px) is erased by it and the path then
        # parks off-scale, so fall back to thin-curve mode (0 = line removal, see build_cost) and keep
        # whichever result stays on the track more.
        kw = dict(locals()); kw.pop("tgd", None); kw.pop("separation", None); kw.pop("remove_straight_grid", None)
        kw.update(mask_other=False)
        T3 = trace_track(**{**kw, "min_width": 3})
        off3 = float((T3["off_left"] | T3["off_right"]).mean())
        if off3 <= 0.5:
            return T3
        T0 = trace_track(**{**kw, "min_width": 0})
        if float((T0["off_left"] | T0["off_right"]).mean()) < off3:
            T0["params"]["thin_fallback"] = True
            return T0
        return T3
    if grid_removed == "straight":
        # straightened scan: grid lines are exact columns / rows; erase them (crossings kept and
        # bridged). The erased lines are paper, so they are neither followed nor neutral corridors.
        panel, Gm, _ = remove_straight_grid(panel, return_masks=True, along_lines=keep_along_lines)
        panel = _drop_border_strips(panel)
        between = Gm.mean(axis=1) < 0.9                       # rows off the depth lines
        ruled_rows = ~between                                 # erased depth lines (a curve crosses under them)
        grid_x = _grid_columns(Gm[between].mean(axis=0) if between.any() else np.zeros(Gm.shape[1]))
        # the border lines are erased with the grid: ink left at a track edge is a curve hugging the
        # edge, so no edge columns are excluded and only a path parked off the track is off-scale
        gcols, edge_frac = [], 0.0
    elif grid_removed:
        from pylogdigitizer.separation import remove_grid_cached
        # erased grid columns are paper now: no line_neutral corridor (the tracer would ride the
        # empty column); grid_veto (seg model) stays on as the backstop for any leftover lines
        panel = remove_grid_cached(panel, use_seg=grid_removed == "seg")
        gcols = list(exclude_cols or [])
    else:
        vl = tgd.vertical_lines(panel[: min(len(panel), 20000)], grid_frac)
        gcols = [(l["x0"] - grid_pad, l["x1"] + grid_pad) for l in vl] + list(exclude_cols or [])
    if grid_removed == "straight" and offscale_cost is not None:
        # the grid is known here: ink left on the panel is curve, and a paper gap is most likely curve
        # erased along a grid line, so the trace crosses it; it parks off-scale only where the track is
        # empty for a long stretch (as in trace_multi)
        offscale_cost = max(offscale_cost, 0.98)
    if prefer_style and prefer is None:
        prefer = _style_mask(panel if grid_removed == "straight" else remove_straight_grid(panel), prefer_style)
    cost_conv, lab = build_cost(panel, gcols, min_width=min_width, fy=fy, fx=fx, min_area=min_area,
                                straight_len=straight_len, return_labels=True, line_neutral=line_neutral,
                                center_weight=center_weight, line_frac=line_frac,
                                edge_curve=grid_removed == "straight")
    cost = cost_conv
    line_cells = cost_conv == 0.8 if paper_jump else None   # ruled-line rows off the curve (build_cost line_row_cost)
    seg_p = None
    if seg:
        from pylogdigitizer import segmentation as sgm
        import cv2
        pc = sgm.curve_probability(panel, None if seg is True else seg)
        hh, ww = cost_conv.shape
        pc = pc[: hh * fy, : ww * fx]
        pc = np.pad(pc, ((0, hh * fy - pc.shape[0]), (0, ww * fx - pc.shape[1])))
        seg_p = pc.reshape(hh, fy, ww, fx).max(axis=(1, 3))
        # the model may only re-rank ink the conventional cost kept: cells it already ruled out
        # (paper, straight grid / reference lines, line rows) stay ruled out
        blend = ((1 - seg_mix) * cost_conv + seg_mix * (1.0 - seg_p)).astype(cost_conv.dtype)
        keep = cost_conv >= 0.99
        # line bands keep the conventional cost: the model must not make a (thick) depth line
        # attractive (it is grid, even where it scores it as curve)
        from pylogdigitizer.separation import hline_bands, band_rows_mask
        rb = band_rows_mask(len(panel), hline_bands(panel))[: hh * fy]
        rb = np.pad(rb, (0, hh * fy - len(rb))).reshape(hh, fy).any(axis=1)
        keep |= rb[:, None] & (cost_conv > 0)
        cost_conv = np.where(keep, cost_conv, blend).astype(cost_conv.dtype)
        cost = cost_conv
    if grid_veto:
        from pylogdigitizer import segmentation as sgm
        thr = 0.5 if grid_veto is True else float(grid_veto)
        pr = sgm.predict_cached(panel)
        hh, ww = cost_conv.shape
        def _ds(m):
            m = m[: hh * fy, : ww * fx]
            m = np.pad(m, ((0, hh * fy - m.shape[0]), (0, ww * fx - m.shape[1])))
            return m.reshape(hh, fy, ww, fx).mean(axis=(1, 3))
        ink_ds = _ds(np.asarray(panel, np.float32))
        pg = _ds(pr[sgm.GRID] * panel) / np.maximum(ink_ds, 1e-6)
        pcv = _ds(pr[sgm.CURVE] * panel) / np.maximum(ink_ds, 1e-6)
        veto = (ink_ds > 0) & (pg >= thr) & (pcv < 0.3)
        cost_conv = np.where(veto, np.maximum(cost_conv, 0.97), cost_conv).astype(cost_conv.dtype)
        cost = cost_conv
    if prefer is not None:
        hh, ww = cost.shape
        pm = np.asarray(prefer, bool)[: hh * fy, : ww * fx]
        pm = np.pad(pm, ((0, hh * fy - pm.shape[0]), (0, ww * fx - pm.shape[1])))
        pm = pm.reshape(hh, fy, ww, fx).any(axis=(1, 3))
        other = (cost_conv < 0.99) & ~pm           # ink outside the mask: still usable, at a price
        cost_conv = np.where(other, np.minimum(cost_conv + prefer_cost, 0.98), cost_conv).astype(cost_conv.dtype)
        cost = cost_conv
    v61, rel_x = None, None
    if prob_map is None:
        cost_mode = ml_fallback(cost_mode, ml_model)
    if cost_mode != "conventional":
        import cv2
        from pylogdigitizer import ml_models
        H_dp, W_dp = cost_conv.shape
        if fy < 3 and H_dp >= 24:
            k_ml = max(1, 3 // fy)
            h3 = H_dp // k_ml
            cost3 = cost_conv[: h3 * k_ml].reshape(h3, k_ml, W_dp).min(axis=1)
            feat3 = ml_models.extract_track_features(panel, cost3, fy=fy * k_ml, fx=fx)
            if prob_map is None:
                resolved_model = _resolve_default_ml_model(ml_model)
                prob3 = ml_models.predict_track_probabilities(
                    panel, cost3, model=resolved_model, fy=fy * k_ml, fx=fx, feat=feat3
                )
                prob_map = cv2.resize(prob3, (W_dp, H_dp), interpolation=cv2.INTER_LINEAR)
            v61 = cv2.resize(feat3[2], (W_dp, H_dp), interpolation=cv2.INTER_LINEAR)
            rel_x = np.broadcast_to(np.linspace(0.0, 1.0, W_dp, dtype=np.float32)[None, :], (H_dp, W_dp))
        else:
            feat = ml_models.extract_track_features(panel, cost_conv, fy=fy, fx=fx)
            if prob_map is None:
                resolved_model = _resolve_default_ml_model(ml_model)
                prob_map = ml_models.predict_track_probabilities(
                    panel, cost_conv, model=resolved_model, fy=fy, fx=fx, feat=feat
                )
            v61, rel_x = feat[2], feat[6]
        cost = build_ml_cost(
            cost_conv,
            prob_map,
            v61=v61,
            rel_x=rel_x,
            mode=cost_mode,
            ml_weight=ml_weight,
            caliper_weight=caliper_weight,
        )
    if paper_jump:    # a ruled depth line is paper for a sideways hop (crossing it stays as cheap as paper)
        cost = np.where(line_cells, np.maximum(cost, 0.99), cost)
        gap = int(round(paper_gap_frac * cost.shape[1]))
        if gap > 1:   # short gaps along a line (dashes, dots) are not paper
            import cv2
            ink_ = (cost < 0.99).astype(np.uint8)
            bridged = cv2.morphologyEx(ink_, cv2.MORPH_CLOSE, np.ones((1, gap), np.uint8)).astype(bool)
            cost = np.where(bridged & (cost >= 0.99), 0.985, cost)
    if avoid_mask is not None:   # ink of another curve's line: not free ink for this one
        import cv2
        am = np.asarray(avoid_mask, np.uint8)[: cost.shape[0] * fy]
        am = cv2.resize(am, (cost.shape[1], cost.shape[0]), interpolation=cv2.INTER_AREA) > 0
        cost = np.where(am[: len(cost)], np.maximum(cost, avoid_cost), cost)
    if bounds is not None:   # stay between the neighbouring curves (no crossing)
        cost = cost.copy(); xc = (np.arange(cost.shape[1]) + 0.5) * fx
        for k_, side in ((0, -1), (1, 1)):
            if bounds[k_] is None:
                continue
            b_ = np.asarray(bounds[k_], float); hh = min(len(cost), len(b_))
            with np.errstate(invalid="ignore"):
                out = (xc[None, :] < b_[:hh, None] - bound_tol) if side < 0 else (xc[None, :] > b_[:hh, None] + bound_tol)
            cost[:hh][out] = 1.5          # dearer than paper and the off-scale pad
    if avoid_paths:   # multi-curve: a curve already traced is no longer free ink (see trace_multi)
        cost = cost.copy(); hh = min(len(cost), *(len(p_) for p_ in avoid_paths))
        cols = np.arange(cost.shape[1])[None, :]
        for p_ in avoid_paths:
            pp = np.asarray(p_[:hh], int)[:, None]
            band = np.abs(cols - pp) <= avoid_band
            cost[:hh][band] = np.maximum(cost[:hh][band], avoid_cost)   # penalized, still crossable
    pad = 1 if offscale_cost is not None else 0
    single = (np.pad(cost, ((0, 0), (pad, pad)), constant_values=offscale_cost), np.pad(lab, ((0, 0), (pad, pad))))
    w0 = cost.shape[1]; shift = 0
    if wrap in ("right", "left"):
        # wrap-around: the track continued by a dearer copy of itself one width further out
        cp = cost + wrap_cost
        cost, lab = (np.hstack([cost, cp]) if wrap == "right" else np.hstack([cp, cost])), np.hstack([lab, lab])
        shift = w0 if wrap == "left" else 0          # main track columns start here
    if pad:  # virtual off-scale columns: the path parks there when the curve leaves the track
        cost = np.pad(cost, ((0, 0), (1, 1)), constant_values=offscale_cost)
        lab = np.pad(lab, ((0, 0), (1, 1)))
    anc = [((r - row0) / fy, x / fx + pad + shift) for r, x in anchors_px] if anchors_px else None
    path = trace(cost, max_step=max_step, smooth=smooth, seg_weight=seg_weight, anchors=anc,
                 labels=lab, switch_cost=switch_cost, use=use, paper_jump=paper_jump,
                 paper_free=int(round(paper_free_frac * w0)))
    # the run centre may use the lowest-cost cells only when the cost is the plain centre weight;
    # ML / blend / seg / grid-veto costs vary per cell, and their minimum can sit at a stroke edge
    centre_min = bool(center_weight > 0 and cost_mode == "conventional" and not seg and not grid_veto)
    keep = {int(np.clip(round((r - row0) / fy - 0.5), 0, len(path) - 1)): float(x)
            for r, x in anchors_px} if anchors_px else None
    fin = dict(centreline=centreline, line_neutral=line_neutral, min_cost_centre=centre_min)
    if wrap in ("right", "left"):
        # positions on the paper from the track itself (same as without ``wrap``); the doubled track
        # only decides which rows are on the wrapped part
        Td = finish_trace(cost, path, row0, fy, fx, pad, edge_frac, keep=keep and {k: v + shift * fx for k, v in keep.items()},
                          track_w=w0, **fin)
        T = finish_trace(single[0], _fold_path(path, w0, pad, wrap), row0, fy, fx, pad, edge_frac, keep=keep, **fin)
        T = _fold_wrap(T, Td, w0 * fx, wrap); lab = single[1]
    else:
        T = finish_trace(cost, path, row0, fy, fx, pad, edge_frac, keep=keep, **fin)
    if prob_map is not None:
        p_along = prob_map[np.arange(len(T["path"])), T["path"]]
        k = np.ones(15) / 15.0
        T["ml_conf"] = np.clip(np.convolve(p_along, k, mode="same"), 0.0, 1.0)
        T["prob_map"] = prob_map
    if grid_removed == "straight" and centreline:   # last pass at 1 px on the grid-free panel
        # tip rule on grid-free ink only; depth-line body ink is applied later in
        # trace_by_lines once neighbour positions are known
        T["ruled_rows"] = ruled_rows
        T = refine_trace(T, panel, px_per_ft, grid_x, use_style=use_style,
                          prefer_style=prefer_style, legend=legend, rgb=rgb)
        T["grid_cols"] = grid_x
        T = follow_edge_wraps(T, panel, wrap)
    # reseed_edge_wraps is applied once on the finished stitched trace
    # (AssistedSession._update_values / digitize_curve), not on each interval piece.
    from pylogdigitizer.separation import hline_bands, thick_band_anchors
    T["depth_line_rows"] = [row0 + r for r in thick_band_anchors(hline_bands(panel))]   # heavy depth lines
    if grid_removed:
        T["traced_panel"] = panel
        apply_off_ink_null(T, panel)
    T.update(
        labels=lab,
        cost_conv=cost_conv,
        cost_mode=cost_mode,
        prob_map=prob_map,
        ml_prob=prob_map,
        _v61=v61,
        _rel_x=rel_x,
        params=dict(
            max_step=max_step,
            smooth=smooth,
            seg_weight=seg_weight,
            switch_cost=switch_cost,
            paper_jump=paper_jump,
            paper_free=int(round(paper_free_frac * w0)),
            use=use,
            edge_frac=edge_frac,
            cost_mode=cost_mode,
            ml_weight=ml_weight,
            caliper_weight=caliper_weight,
            centreline=centreline,
            line_neutral=line_neutral,
            min_cost_centre=centre_min,
            refine=grid_removed == "straight" and centreline,
            px_per_ft=px_per_ft,
            wrap=wrap,
            reseed_edge_wraps=bool(reseed_edge_wraps),
            use_style=bool(use_style),
            prefer_style=prefer_style,
            legend=legend,
        ),
    )
    return T


def _fold_path(path: np.ndarray, w0: int, pad: int, wrap: str) -> np.ndarray:
    """DP columns on the doubled (wrap) track -> columns on the track itself (outer off-scale columns kept)."""
    pp = np.asarray(path)
    i = pp - pad - (w0 if wrap == "left" else 0)                             # main track columns at 0..w0-1
    i = np.where(i >= w0, i - w0, i) if wrap == "right" else np.where(i < 0, i + w0, i)
    if pad:
        i = np.where(pp == 0, -1, np.where(pp == 2 * w0 + 1, w0, i))
    return (i + pad).astype(np.int32)


def _fold_wrap(T: dict, Td: dict, W: float, wrap: str) -> dict:
    """``wrapped`` (rows on the wrapped part) and ``x_unwrapped`` (continuous position) from the trace
    on the doubled track ``Td``; ``T`` is the same path on the track itself."""
    xu = np.asarray(Td["x"], float) - (W if wrap == "left" else 0)       # main track at 0..W
    wr = (xu >= W) if wrap == "right" else (xu < 0)
    # main rows keep the plain trace's x, except the rows next to a wrap where the two disagree (the
    # plain trace joins the edges straight across the track there)
    use = wr.copy(); dis = np.abs(np.asarray(T["x"], float) - xu) > 3
    for a, b in _runs_of(wr):
        while a > 0 and dis[a - 1]:
            a -= 1; use[a] = True
        while b < len(wr) and dis[b]:
            use[b] = True; b += 1
    xu = np.where(use, xu, T["x"])
    T.update(wrapped=wr, x_unwrapped=xu, x=np.where(wr, xu - W if wrap == "right" else xu + W, xu))
    return T


def follow_edge_wraps(T: dict, clean: np.ndarray, wrap: str, edge_frac: float = 0.03,
                      max_jump: float = 0.4, max_follow: int = 400,
                      near_frac: float = 0.12, max_flicker: int = 10) -> dict:
    """Off-scale stretches of a wrap-around trace, read again from the ink (straightened scan).

    Where the trace parks at a track edge, the curve often goes past the ``wrap`` edge and comes back
    in from the other edge, crossing it again and again. Row by row through such a stretch, the
    candidates are the ink runs in the track; a run touching the other edge (within ``edge_frac``),
    or any run once the line is on its wrapped part, also counts one full scale width further out. The one nearest the previous row's position
    (on that continuous scale) is taken when it is within ``max_jump`` of the track width: the two
    pieces must join as one line, else the row stays off-scale (null).
    The same is done where the traced line itself runs out to the ``wrap`` edge (within
    ``near_frac`` of the width; the tracer jumped back inside instead of parking): from there the line is followed onto its wrapped part, at most
    ``max_follow`` rows, through flicker at the edge (at most ``max_flicker`` rows in a row on the
    main side), until it comes back inside the track; nothing changes when no row lands on the wrapped part.
    Updates ``x``, ``wrapped``, ``x_unwrapped``, ``off_left`` / ``off_right``."""
    if wrap not in ("right", "left") or T.get("wrapped") is None:
        return T
    clean = np.asarray(clean, bool); h, W = clean.shape
    rows = np.clip((np.asarray(T["rows"], float) - T["row0"]).astype(int), 0, h - 1)
    x = np.asarray(T["x"], float).copy(); wr = np.asarray(T["wrapped"], bool).copy()
    offl = np.asarray(T["off_left"], bool).copy(); offr = np.asarray(T["off_right"], bool).copy()
    sgn = 1.0 if wrap == "right" else -1.0
    e = max(2, int(round(edge_frac * W)))
    u = x + sgn * W * wr                                  # continuous position

    gc = np.asarray(T.get("grid_cols", ()), float)

    def runs(k, specks=True):                             # ink runs [p, q), thin bits on a faint grid column
        d = np.diff(np.r_[0, clean[rows[k]].astype(np.int8), 0])   # left out (and 1-px specks inside the
        return [(p, q) for p, q in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1))   # track if not specks)
                if not (q - p <= 4 and len(gc) and np.abs(gc - (p + q - 1) / 2.0).min() <= 2)
                and (specks or not (q - p <= 1 and e <= p and q <= W - e))]

    def step(k, prev):
        """Best (u, x, wrapped) for row k near ``prev``, or None."""
        cand = []
        inside = prev >= W if wrap == "right" else prev < 0          # already on the wrapped part
        for p, q in runs(k, specks=inside):               # run [p, q); on the main part a speck is no stepping stone
            c = (p + q) / 2.0
            cand.append((c, c, False))
            if inside or (wrap == "right" and p < e) or (wrap == "left" and q > W - e):
                cand.append((c + sgn * W, c, True))       # the wrapped piece, one width further out
        if not cand:
            return None
        best = min(cand, key=lambda t: abs(t[0] - prev))
        return best if abs(best[0] - prev) <= max_jump * W else None

    for a, b in _runs_of(offl | offr):
        if a == 0:
            continue
        prev = u[a - 1]
        for k in range(a, b):
            got = step(k, prev)
            if got is None:
                continue
            u[k], x[k], wr[k] = got; prev = u[k]
            offl[k] = offr[k] = False
    # the line itself runs out at the wrap edge (no parked rows: the tracer jumped back inside):
    # follow it onto its wrapped part from there, until it comes back across the edge
    k, n, near = 1, len(x), max(e, int(round(near_frac * W)))
    while k < n - 1:
        xi = int(round(x[k]))
        at_edge = (not wr[k]) and 0 <= xi < W and clean[rows[k], xi] and any(
            p <= xi < q and (q > W - near if wrap == "right" else p < near) for p, q in runs(k))
        if not at_edge:
            k += 1
            continue
        prev, j, path, flick = float(x[k]), k + 1, [], 0
        while j < n and len(path) <= max_follow:
            got = step(j, prev)
            if got is None or not (got[2] or (got[0] >= W - near if wrap == "right" else got[0] < near)):
                break                                     # lost, or back inside the track on its main part
            flick = 0 if got[2] else flick + 1
            if flick > max_flicker:                       # riding the edge (a border line), not crossing it
                break
            path.append((j, got)); prev = got[0]; j += 1
        last = max([i for i, (_, g) in enumerate(path) if g[2]], default=-1)
        path = path[:last + 1]                            # keep it only up to its last wrapped row
        for jj, (uu, xx, ww) in path:
            u[jj], x[jj], wr[jj] = uu, xx, ww
            offl[jj] = offr[jj] = False
        k = j if path else k + 1
    T = dict(T, x=x, wrapped=wr, x_unwrapped=u, off_left=offl, off_right=offr)
    return T



def _panel_ink(panel: np.ndarray) -> np.ndarray:
    a = np.asarray(panel)
    if a.dtype == np.bool_ or (a.size and float(np.max(a)) <= 1):
        return a.astype(bool)
    return a > 20


def _ink_runs(row: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.r_[0, np.asarray(row, np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def reseed_opposite_edge_wraps(T: dict, panel: np.ndarray, wrap: str,
                               px_per_ft: float | None = None,
                               window_ft: float = 8.0, edge_frac: float = 0.08,
                               min_inward_frac: float = 0.08, min_stroke_ft: float = 3.0,
                               close_gap_ft: float = 2.0, hline_frac: float = 0.6) -> dict:
    """When the path sits near a track edge and a strong curve stroke appears at the
    opposite edge within a short depth window, treat that as a wrap: re-seed on
    the opposite stroke and keep wrap state until that stroke ends.

    A full-width depth line is not a curve stroke. A stroke that has already been
    running along the opposite edge is not an appearance. A run that bridges the path
    to the opposite edge is an on-scale crossing, not a wrap. Wrap state ends only
    when that wrap stroke itself ends (plus the short close-out used to merge
    stroke gaps), not on every later row after a return. A return is not re-seeded;
    leftover wrap flags after the stroke ends, with the path still at the entry
    edge, are treated as main scale.
    ``wrap`` is the edge the curve leaves through.
    Updates ``x``, ``wrapped``, ``x_unwrapped``, ``off_left`` / ``off_right``.
    """
    if wrap not in ("right", "left"):
        return T
    ink = _panel_ink(panel)
    h, W = ink.shape
    rows = np.clip((np.asarray(T["rows"], float) - T["row0"]).astype(int), 0, h - 1)
    x = np.asarray(T["x"], float).copy()
    wr = (np.asarray(T["wrapped"], bool).copy() if T.get("wrapped") is not None
          else np.zeros(len(x), bool))
    offl = np.asarray(T["off_left"], bool).copy()
    offr = np.asarray(T["off_right"], bool).copy()
    n = len(x)
    e = max(3, int(round(edge_frac * W)))
    min_in = max(e + 2, int(round(min_inward_frac * W)))
    fy = int(T.get("fy") or 3)
    ppf = float(px_per_ft or (T.get("params") or {}).get("px_per_ft") or fy / 0.2)
    win = max(3, int(round(window_ft * ppf / max(fy, 1))))
    min_len = max(2, int(round(min_stroke_ft * ppf / max(fy, 1))))
    close = max(1, int(round(close_gap_ft * ppf / max(fy, 1))))
    pad_start = close

    def is_hline(row):
        return float(np.asarray(row, float).mean()) >= hline_frac

    def strong(ri, side):
        row = ink[int(ri)]
        if is_hline(row):
            return None
        best = None
        for p, q in _ink_runs(row):
            if q - p < min_in:
                continue
            ok = (side == "left" and p < e) or (side == "right" and q > W - e)
            if ok and (best is None or (q - p) > (best[1] - best[0])):
                best = (p, q)
        return best

    def strokes(side):
        on = np.array([strong(rows[i], side) is not None for i in range(n)], bool)
        out = []; i = 0
        while i < n:
            if not on[i]:
                i += 1; continue
            a = last = i; i += 1
            while i < n:
                if on[i]:
                    last = i; i += 1; continue
                j = i
                while j < n and j - last <= close and not on[j]:
                    j += 1
                if j < n and on[j] and j - last <= close:
                    last = j; i = j + 1; continue
                break
            if last - a + 1 >= min_len:
                out.append((a, last + 1))
            i = max(i, last + 1)
        return out

    def bridged(a, b, x0, side_to):
        target = e if side_to == "left" else W - 1 - e
        lo, hi = (float(x0), float(target)) if x0 < target else (float(target), float(x0))
        span = max(1.0, hi - lo)
        for i in range(a, min(n, b + 1)):
            row = ink[rows[i]]
            if is_hline(row):
                continue
            cov = 0.0
            for p, q in _ink_runs(row):
                cov += max(0.0, min(q, hi) - max(p, lo))
            if cov >= 0.5 * span:
                return True
        return False

    def near_side(i):
        xi = x[i]
        left = (np.isfinite(xi) and xi <= e) or bool(offl[i]) or (bool(wr[i]) and wrap == "right")
        right = (np.isfinite(xi) and xi >= W - e) or bool(offr[i]) or (bool(wr[i]) and wrap == "left")
        if left and right:
            return ("left" if wrap == "right" else "right") if wr[i] else wrap
        if right:
            return "right"
        if left:
            return "left"
        return None

    def follow(j, side, wrapped_flag):
        run = strong(rows[j], side)
        if run is None:
            return j
        prev_run, prev = run, 0.5 * (run[0] + run[1])
        x[j] = prev; wr[j] = wrapped_flag; offl[j] = offr[j] = False
        last, miss = j, 0
        band = max(min_in, int(round(0.12 * W)))
        for t in range(j + 1, n):
            row = ink[rows[t]]
            if is_hline(row):
                continue
            run = strong(rows[t], side)
            picked = None
            if run is not None and abs(0.5 * (run[0] + run[1]) - prev) <= 0.4 * W:
                picked = run
            else:
                for p, q in _ink_runs(row):
                    if q + band >= prev_run[0] and p - band <= prev_run[1]:
                        c = 0.5 * (p + q)
                        if picked is None or abs(c - prev) < abs(0.5 * (picked[0] + picked[1]) - prev):
                            picked = (p, q)
            if picked is None:
                miss += 1
                if miss > close:
                    break
                continue
            miss = 0
            prev_run, prev = picked, 0.5 * (picked[0] + picked[1])
            x[t] = prev; wr[t] = wrapped_flag; offl[t] = offr[t] = False
            last = t
            other = "left" if side == "right" else "right"
            if (t + 1 < n and strong(rows[t], other) is not None
                    and strong(rows[max(0, t - close - 1)], other) is None):
                break
        return last

    strokes_L, strokes_R = strokes("left"), strokes("right")
    k = 1
    while k < n - 1:
        side_a = near_side(k)
        if side_a is None:
            k += 1; continue
        entry = "left" if wrap == "right" else "right"
        # Re-seed only a new wrap: path at the wrap-exit edge, opposite stroke
        # appears. Ending wrap state is the post-pass below, not a return re-seed.
        if side_a == entry:
            k += 1; continue
        side_b = "left" if side_a == "right" else "right"
        pool = strokes_L if side_b == "left" else strokes_R
        hit = None
        for a, b in pool:
            if a < k - pad_start or a > k + win or b <= k:
                continue
            if bridged(k, min(n - 1, k + win), x[k], side_b):
                continue
            hit = (max(a, k), side_b)
            break
        if hit is None:
            k += 1; continue
        seed, side_b = hit
        wrapped_flag = (side_b != wrap)
        last = follow(seed, side_b, wrapped_flag)
        k = last + 1

    # Wrap state ends when the wrap stroke itself ends, plus the same short
    # close-out already used to merge stroke gaps. Leftover flags after that,
    # while the path is still at the entry edge, are main scale. A later wrap
    # can still start from the wrap-exit edge. Thin wraps the stroke detector
    # missed are left alone.
    entry = "left" if wrap == "right" else "right"
    near_e = max(e, int(round(0.12 * W)))
    entry_strokes = strokes_L if entry == "left" else strokes_R
    for p, q in list(_runs_of(wr)):
        starters = [(a, b) for a, b in entry_strokes
                    if a < q and b > p and a <= p + win]
        if not starters:
            continue
        end = max(b for a, b in starters)
        for i in range(end + close, q):
            xi = x[i]
            if not np.isfinite(xi):
                continue
            at_entry = (xi <= near_e) if wrap == "right" else (xi >= W - near_e)
            if at_entry:
                wr[i] = False

    xu = x + (W if wrap == "right" else -W) * wr.astype(float)
    return dict(T, x=x, wrapped=wr, x_unwrapped=xu, off_left=offl, off_right=offr)


def _runs_of(m) -> list[tuple[int, int]]:
    """Intervals [a, b) of consecutive True values."""
    e = np.flatnonzero(np.diff(np.r_[0, np.asarray(m, np.int8), 0]))
    return [(int(a), int(b)) for a, b in zip(e[::2], e[1::2])]


def roughness(x: np.ndarray, k: int = 25) -> float:
    """Median |x - running mean(x, k)| over on-track samples: high for a log with thin-bed detail
    (GR, SP-free resistivity), low for smooth companions (caliper, bit size, tension). The median
    keeps a few hops between curves from passing as detail."""
    x = np.asarray(x, float)
    if len(x) < 2 * k:
        return 0.0
    sm = np.convolve(x, np.ones(k) / k, "same")
    return float(np.median(np.abs(x - sm)[k:-k]))


def untangle(a: np.ndarray, b: np.ndarray, near: float = 4.0, w: int = 6) -> np.ndarray:
    """Two traces that touch/cross: the DP keeps whichever branch is cheaper at each crossing, so
    each trace can hop between curves. Split at contacts (|a-b| <= near) and, per contact, keep or
    swap the following segment so the slope across the contact is continuous (curves pass
    through crossings). Returns a boolean per row: True where a and b should be exchanged."""
    a = np.asarray(a, float); b = np.asarray(b, float); n = len(a)
    touch = np.abs(a - b) <= near
    swap = np.zeros(n, bool)
    if not touch.any():
        return swap
    i, cur = 0, False
    while i < n:
        if not touch[i]:
            swap[i] = cur; i += 1; continue
        j = i
        while j < n and touch[j]:
            j += 1
        if i - w >= 0 and j + w <= n:
            A, B = (b, a) if cur else (a, b)          # current identity of the "a" curve before i
            sa = (A[i] - A[i - w]) / w
            keep = abs((A[j + w - 1] - A[j - 1]) / w - sa) + abs((B[j + w - 1] - B[j - 1]) / w - (B[i] - B[i - w]) / w)
            flip = abs((B[j + w - 1] - B[j - 1]) / w - sa) + abs((A[j + w - 1] - A[j - 1]) / w - (B[i] - B[i - w]) / w)
            if flip < keep:
                cur = not cur
        swap[i:j] = cur
        i = j
    return swap


def path_widths(panel: np.ndarray, T: dict, search: int = 2) -> np.ndarray:
    """Horizontal stroke width (px) of the ink under the path at every path row (0 = no ink
    within ``search`` px). Line style signal: a thick curve vs a thin one."""
    p = np.asarray(panel, bool); h, w = p.shape
    r = np.clip((np.asarray(T["rows"]) - T.get("row0", 0)).astype(int), 0, h - 1)
    x = np.clip(np.asarray(T["x"]).astype(int), 0, w - 1)
    out = np.zeros(len(r), np.float32)
    for i, (y, c) in enumerate(zip(r, x)):
        row = p[y]
        lo, hi = max(0, c - search), min(w, c + search + 1)
        hit = np.flatnonzero(row[lo:hi])
        if not len(hit):
            continue
        k = lo + hit[np.argmin(np.abs(lo + hit - c))]
        a = k
        while a > 0 and row[a - 1]:
            a -= 1
        b = k
        while b < w - 1 and row[b + 1]:
            b += 1
        out[i] = b - a + 1
    return out


def path_style(panel: np.ndarray, T: dict) -> dict:
    """LAS-free line style of a traced candidate: width (median stroke width on ink, px), ink
    (share of on-track rows on ink: < ~0.7 = dashed/dotted) and dash_period (rows between ink
    gaps, from the autocorrelation of the on/off signal; 0 = solid)."""
    wd = path_widths(panel, T)
    track = ~(T["off_left"] | T["off_right"])
    on = (wd > 0) & track
    width = float(np.median(wd[on])) if on.any() else 0.0
    ink = float(on[track].mean()) if track.any() else 0.0
    period = 0.0
    sig = on[track].astype(float)
    if len(sig) > 200 and 0.1 < ink < 0.9:
        sig = sig - sig.mean()
        ac = np.correlate(sig[:4000], sig[:4000], "full")[len(sig[:4000]) - 1:]
        ac = ac / max(ac[0], 1e-9)
        lag = int(np.argmax(ac[3:200])) + 3
        if ac[lag] > 0.2:
            period = float(lag * T["fy"])
    return dict(width=width, ink=ink, dash_period=period, widths=wd)


def style_distance(a: dict, b: dict) -> float:
    """Distance between two line styles (widths in px, ink share, dashed or not)."""
    dw = abs(a["width"] - b["width"]) / max(1.0, max(a["width"], b["width"]))
    di = abs(a["ink"] - b["ink"])
    dd = float((a.get("dash_period", 0) > 0) != (b.get("dash_period", 0) > 0))
    return dw + di + 0.5 * dd


def restyle_segments(A: dict, B: dict, wa: np.ndarray, wb: np.ndarray, near: float = 4.0,
                     min_len: int = 20) -> np.ndarray:
    """Per-segment curve identity by line style: between contacts of two traces, swap a segment
    when its stroke widths match the other trace's overall width better (a thick and a thin curve
    that the DP exchanged at a crossing). Returns a boolean per row: True = exchange."""
    a, b = np.asarray(A["path"], float), np.asarray(B["path"], float)
    n = len(a)
    swap = np.zeros(n, bool)
    oa, ob = wa > 0, wb > 0
    if oa.sum() < 50 or ob.sum() < 50:
        return swap
    touch = np.abs(a - b) <= near
    starts = np.flatnonzero(np.diff(np.r_[1, touch.astype(np.int8)]) == -1)
    ends = np.flatnonzero(np.diff(np.r_[touch.astype(np.int8), 1]) == 1) + 1
    segs = []
    for s0, e0 in zip(starts, ends):
        if e0 - s0 < min_len:
            continue
        sa, sb = wa[s0:e0][oa[s0:e0]], wb[s0:e0][ob[s0:e0]]
        if len(sa) < min_len // 2 or len(sb) < min_len // 2:
            continue
        d = float(np.median(sa) - np.median(sb))
        if abs(d) >= 1.5:               # widths tell the two curves apart here
            segs.append((s0, e0, d > 0))
    if not segs:
        return swap
    la = sum(e0 - s0 for s0, e0, t in segs if t)          # rows where A is the thicker one
    lb = sum(e0 - s0 for s0, e0, t in segs if not t)
    a_thick = la >= lb
    for s0, e0, t in segs:
        if t != a_thick:
            swap[s0:e0] = True
    return swap
    ga, gb = np.median(wa[oa]), np.median(wb[ob])
    if abs(ga - gb) < 1.5:          # same style: width cannot tell them apart
        return swap
    touch = np.abs(a - b) <= near
    starts = np.flatnonzero(np.diff(np.r_[1, touch.astype(np.int8)]) == -1)
    ends = np.flatnonzero(np.diff(np.r_[touch.astype(np.int8), 1]) == 1) + 1
    for s0, e0 in zip(starts, ends):
        if e0 - s0 < min_len:
            continue
        sa, sb = wa[s0:e0][oa[s0:e0]], wb[s0:e0][ob[s0:e0]]
        if len(sa) < min_len // 2 or len(sb) < min_len // 2:
            continue
        ma, mb = np.median(sa), np.median(sb)
        keep = abs(ma - ga) + abs(mb - gb)
        flip = abs(ma - gb) + abs(mb - ga)
        if flip + 1.0 < keep:
            swap[s0:e0] = True
    return swap


def candidate_features(T: dict) -> dict:
    """LAS-free description of one traced candidate, for choosing between curves in one track.
    on_track: share of rows inside the track (not parked off-scale); on_ink: share on ink;
    spread: 5-95 % range of the on-track x as a share of the track width; rough: thin-bed detail
    (median deviation from a 25-sample running mean) as a share of the width; flat: share of rows
    within 1 % of the width of a 201-sample running median (a near-constant curve: caliper, bit size)."""
    track = ~(T["off_left"] | T["off_right"])
    width = max(1.0, float(T["cost"].shape[1] - 2 * T["pad"]) * T["fx"])
    x = np.asarray(T["x"], float)
    xs = x[track]
    f = dict(on_track=float(track.mean()), on_ink=float(T.get("on_ink", np.nan)))
    if len(xs) < 60:
        return dict(f, spread=0.0, rough=0.0, flat=1.0)
    lo, hi = np.percentile(xs, [5, 95])
    k = min(201, len(xs) // 2 * 2 - 1)
    med = np.array([np.median(xs[max(0, i - k // 2):i + k // 2 + 1]) for i in range(0, len(xs), 5)])
    med = np.interp(np.arange(len(xs)), np.arange(0, len(xs), 5), med)
    f.update(spread=float((hi - lo) / width), rough=float(roughness(xs) / width),
             flat=float(np.mean(np.abs(xs - med) <= 0.01 * width)))
    return f


def auto_pick_score(f: dict) -> float:
    """Score for "auto": the curve a gamma-ray track is scaled for uses the track (stays on scale,
    swings across a good part of the width, has thin-bed detail); a companion that is nearly
    constant or mostly parked off-scale scores low. Uses the traced geometry only - no LAS."""
    return f["on_track"] * min(1.0, f["on_ink"] / 0.8) * (1.0 - f["flat"]) * (f["spread"] + 4.0 * f["rough"])


_ROW_KEYS = ("path", "path_padded", "x", "conf", "off_left", "off_right", "wrapped", "x_unwrapped")


def _swap_rows(A: dict, B: dict, sw: np.ndarray) -> None:
    """Swap the per-row values of two candidate traces at rows ``sw`` (in place)."""
    sw = np.asarray(sw, bool)
    if not sw.any():
        return
    for k in _ROW_KEYS:
        if k in A and k in B and np.shape(A[k]) == sw.shape:
            A[k], B[k] = np.where(sw, B[k], A[k]), np.where(sw, A[k], B[k])


def trace_multi(panel: np.ndarray, row0: int = 0, n_curves: int = 2, pick: str | int = "auto",
                min_on_ink: float = 0.4, cross: bool = True, style: bool = True,
                legend: list | None = None, legend_target: int = 0, pick_margin: float = 0.0,
                **kw) -> dict:
    """Trace up to ``n_curves`` curves sharing a track: each pass treats the curves already traced
    as used ink (``avoid_cost`` 0.97 by default: a later pass must find other ink, so candidates are
    distinct curves, or the pass is dropped). ``pick``: an index (0 = strongest), "rough" (most
    thin-bed detail), "left" / "right" (two curves that never cross, e.g. two curves of one line
    style: the candidates are sorted row by row and the left or right one is returned) or "auto" (:func:`auto_pick_score`, LAS-free). A pass is kept
    only when at least ``min_on_ink`` of its samples are on ink. ``style``: after the crossing
    untangle, re-assign segments by stroke width (:func:`restyle_segments`). ``legend``: line
    styles read from the track header (header_legend.legend_styles); with ``pick="legend"`` the
    candidate closest to entry ``legend_target`` is returned. ``pick_margin``: with
    pick="auto", a later candidate replaces the first (strongest, cheapest) pass only when its
    auto score is higher by more than this margin (0 = plain argmax). The returned trace dict carries
    ``candidates`` (all traces, each with ``style``) and ``picked``."""
    kw.setdefault("avoid_cost", 0.97)
    # edge-snap guard: parking off-scale must cost more than crossing ink a pass may not follow
    # (used by an earlier candidate, or vetoed as grid, both 0.97); otherwise a candidate drops to
    # the track border wherever its curve passes through such ink. Paper (1.0) still parks.
    kw.setdefault("offscale_cost", max(0.98, float(kw["avoid_cost"]) + 0.01))
    Ts = []
    for _ in range(max(1, n_curves)):
        T = trace_track(panel, row0, avoid_paths=[t["path"] for t in Ts] or None, **kw)
        track = ~(T["off_left"] | T["off_right"])          # off-scale padding is not ink
        c = T["cost"][np.arange(len(T["path_padded"])), T["path_padded"]]
        on = float(np.mean(track & (c < 0.9)))
        T["on_ink"] = on
        if Ts and on < min_on_ink:
            break
        Ts.append(T)
    sided = isinstance(pick, str) and pick in ("left", "right")
    if sided and len(Ts) == 2:
        # two curves of one style that never cross (e.g. two dashed curves in one track): sort the
        # candidates row by row, so candidate 0 is the left curve and candidate 1 the right one
        A, B = Ts
        # sort by the x that is returned (the centreline), off-scale rows at their side
        side = lambda T_: np.where(T_["off_left"], -np.inf, np.where(T_["off_right"], np.inf, T_["x"]))
        _swap_rows(A, B, side(B) < side(A))
    if cross and not sided and len(Ts) == 2:   # re-assign segments at crossings so each candidate follows one curve
        A, B = Ts
        _swap_rows(A, B, untangle(A["path"], B["path"], near=max(1.0, 4.0 / A["fx"])))
    if style and not sided and len(Ts) == 2:   # per-segment identity by stroke width (thick vs thin curve)
        A, B = Ts
        _swap_rows(A, B, restyle_segments(A, B, path_widths(panel, A), path_widths(panel, B), near=max(1.0, 4.0 / A["fx"])))
    for t in Ts:
        t["style"] = {k: v for k, v in path_style(panel, t).items() if k != "widths"}
    if legend:
        # assign candidates to legend entries (header line samples) by style; the target curve is
        # the entry legend_target (default 0 = first legend entry)
        tgt = legend[min(legend_target, len(legend) - 1)]
        d = [style_distance(t["style"], tgt) for t in Ts]
        for t, dd in zip(Ts, d):
            t["legend_distance"] = dd
        if isinstance(pick, str) and pick == "legend":
            pick = int(np.argmin(d))
    for t in Ts:
        t["features"] = candidate_features(t)
        t["roughness"] = roughness(t["x"][~(t["off_left"] | t["off_right"])])
        t["score"] = auto_pick_score(t["features"])
    if isinstance(pick, (int, np.integer)):
        i = int(min(pick, len(Ts) - 1))
    elif sided:
        i = 0 if (pick == "left" or len(Ts) < 2) else 1
    elif pick == "second":     # the companion curve: second-best auto score (e.g. DPHI beside NPHI)
        order = np.argsort([-t["score"] for t in Ts])
        i = int(order[1] if len(order) > 1 else order[0])
    elif pick == "rough":
        i = int(np.argmax([t["roughness"] for t in Ts]))
    else:   # "auto"
        sc = [t["score"] for t in Ts]
        i = int(np.argmax(sc))
        if i != 0 and sc[i] <= sc[0] + float(pick_margin):
            i = 0
    T = Ts[i]
    T["candidates"] = Ts; T["picked"] = i
    return T


def apply_off_ink_null(T: dict, ink: np.ndarray | None = None, pad: int = 2) -> dict:
    """Mark samples that are not on this curve's ink as null, except off-scale or wrapped rows.

    The path may still hold a straight join across a dotted or dashed gap so tracing can
    continue; output values on those paper rows are NaN. ``ink`` (or ``T["traced_panel"]``)
    is the grid-free panel when present: the current x is tested, so later retraces stay
    honest. Otherwise ``T["on_ink"]`` from the centreline pass is used.
    """
    x0 = T.get("x")
    if x0 is None or len(x0) == 0:
        return T
    n = len(x0)
    x = np.asarray(T["x"], float)
    off = np.zeros(n, bool)
    for k in ("off_left", "off_right", "wrapped"):
        if T.get(k) is not None:
            off |= np.asarray(T[k], bool)[:n]
    panel = ink if ink is not None else T.get("traced_panel")
    on = T.get("on_ink")
    if panel is not None:
        panel = np.asarray(panel, bool)
        H, W = panel.shape
        rows = np.asarray(T.get("rows", np.arange(n)), float)
        r0 = float(T.get("row0", rows[0] if len(rows) else 0))
        rr = np.clip(np.floor(rows - r0).astype(int), 0, H - 1)    # the sample's own pixel row
        on = np.zeros(n, bool)
        for i in np.flatnonzero(np.isfinite(x) & ~off):
            c = int(np.clip(round(x[i]), 0, W - 1))
            a, b = max(0, c - pad), min(W, c + pad + 1)
            on[i] = bool(panel[rr[i], a:b].any())
        if T.get("bridged") is not None:          # rows under an erased depth line, joined by the path
            br = np.asarray(T["bridged"], bool)[:n]
            on[:len(br)] |= br
        T["on_ink"] = on
    elif on is not None:
        on = np.asarray(on, bool)[:n]
        if len(on) < n:
            on = np.pad(on, (0, n - len(on)), constant_values=False)
        T["on_ink"] = on
    else:
        return T
    nul = np.zeros(n, bool) if T.get("null") is None else np.asarray(T["null"], bool)[:n].copy()
    if len(nul) < n:
        nul = np.pad(nul, (0, n - len(nul)), constant_values=False)
    T["null"] = nul | ((~on) & (~off))
    return T


def ink_centreline(cost: np.ndarray, path_padded: np.ndarray, pad: int, fx: int, fy: int = 1,
                   ink_thr: float = 0.5, search: int = 1, max_run_frac: float = 0.35, max_gap: int = 60,
                   max_dash_rows: int = 60, max_dash_frac: float = 0.15, edge_frac: float = 0.02,
                   line_neutral: float = 0.85, min_cost_centre: bool = True,
                   keep: dict | None = None, track_w: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Panel x of a DP path, moved onto the curve ink centreline and joined straight across gaps.

    The DP picks one cell per row and charges the same for holding x through a gap (dash gap, grid
    column, depth line) and stepping sideways later as for going there diagonally, so a raw path can
    run vertically through a gap and then jump (a staircase). A shallow dash is also wider than it
    is tall, so a row-by-row centre of it stays put for its whole height and then jumps to the next
    dash. Here:

    * every row where the path sits on (or within ``search`` cells of) curve ink (``cost < ink_thr``)
      gives a centreline sample: the centre of that ink run, or of its lowest-cost cells when the
      cost map carries a centre weight (half-cell precision);
    * an ink piece that the path visits and that lies flatter than 45 degrees (a dash or dot of a
      shallow stretch, at most ``max_dash_rows`` DP rows tall) is replaced by its two ends along its
      own long axis (from its pixel moments), so neighbouring dashes are joined end to end; pieces
      longer than ``max_dash_frac`` of the track width (a solid excursion, an off-scale spike) keep
      their row centres;
    * a visited ink piece that runs out of one side of the track (an off-scale excursion clipped
      at the edge; within ``edge_frac`` of it, along a run at least twice the stroke width) gives
      samples on that edge wherever it reaches it, so the trace goes out with the ink (and is flagged off-scale there by :func:`finish_trace`);
    * x between samples (gaps up to ``max_gap`` DP rows, not parked off-scale) lies on the straight
      line between them, unless the DP crossed the gap on neutral ink (cost ``line_neutral``: a
      near-vertical stretch given the straight-run cost) and joins the samples at both
      ends without a jump (at least 85 % of its rows): then that ink is the curve and the DP x is kept.

    ``min_cost_centre``: use the centre of a run's lowest-cost cells (right for the plain
    ``center_weight`` cost); False uses the geometric run centre (ML / blend / seg costs vary per
    cell). ``keep``: {DP row: panel x} samples taken as exact (user pins), whatever the ink there.
    ``track_w``: the track width in DP cells the size limits refer to when ``cost`` is wider (the
    doubled track of a wrap-around trace).

    No averaging over rows: samples are the ink itself, gaps are straight joins. Runs longer than
    ``max_run_frac`` of the track (merged with a horizontal line), or much wider than the typical
    stroke along the path (two curves side by side), keep the DP x.
    Returns ``(x, on_ink)``."""
    import cv2
    cost = np.asarray(cost)
    P = np.asarray(path_padded, np.int64)
    h, ncol = cost.shape
    w = ncol - 2 * pad
    on = np.zeros(h, bool)
    if h == 0 or w <= 0:
        return np.zeros(h), on
    x = (np.clip(P - pad, 0, w - 1) * fx + fx / 2).astype(float)
    tw = track_w or w
    max_run = max(3, int(max_run_frac * tw))
    cin = np.ascontiguousarray(cost[:, pad:pad + w])
    ink = cin < ink_thr
    parked = (P < pad) | (P >= pad + w)
    n_lab, lab = cv2.connectedComponents(ink.astype(np.uint8), connectivity=8)
    comp = np.zeros(h, np.int64)
    cell = np.zeros(h, np.int64)
    ra = np.zeros(h, np.int64)
    rb = np.zeros(h, np.int64)
    xr = x.copy()
    for k in range(h):
        if parked[k]:
            continue
        c = int(P[k] - pad)
        row = ink[k]
        cand = [c + d for d in sorted(range(-search, search + 1), key=abs) if 0 <= c + d < w and row[c + d]]
        if not cand:
            continue
        a = b = cand[0]
        while a > 0 and row[a - 1]:
            a -= 1
        while b < w - 1 and row[b + 1]:
            b += 1
        on[k] = True
        comp[k] = lab[k, cand[0]]
        cell[k] = cand[0]
        ra[k], rb[k] = a, b
    runw = rb - ra + 1
    # a run much wider than the stroke is two curves side by side (or a curve merged with a line):
    # its centre lies between them, so such rows keep the DP x
    wide_run = max_run
    if on.any():
        mw = float(np.median(runw[on]))
        wide_run = min(max_run, int(max(2.0 * mw, mw + 3.0)))
    for k in np.flatnonzero(on):
        a, b = int(ra[k]), int(rb[k])
        if b - a + 1 <= wide_run:
            # centre of the run, or of its lowest-cost cells when the cost carries a centre weight
            # (part of a wide stroke may be marked neutral, e.g. a near-vertical stretch)
            if min_cost_centre:
                seg = cin[k, a:b + 1]
                lo = np.flatnonzero(seg <= seg.min() + 1e-6)
                xr[k] = (2 * a + lo[0] + lo[-1]) / 2 * fx + fx / 2
            else:
                xr[k] = (a + b) / 2 * fx + fx / 2
    # flat ink pieces (dashes / dots of a shallow stretch): their two ends along the long axis
    visited = np.unique(comp[on])
    visited = visited[visited > 0]
    flat_ends: dict[int, tuple] = {}
    edge_x: dict[int, float] = {}
    if len(visited):
        yy, xx = np.nonzero(lab)
        ll = lab[yy, xx]
        sel = np.isin(ll, visited)
        yy, xx, ll = yy[sel], xx[sel], ll[sel]
        # a visited piece that runs out of ONE side of the track (an off-scale excursion clipped at
        # the edge): wherever it reaches that edge, the curve is at or past the edge. Pieces are
        # joined across thin vertical grid columns (which split a wide excursion in the cost map).
        ec = max(1, int(round(edge_frac * tw)))
        closed = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))
        n_e, lab_e = cv2.connectedComponents(closed, connectivity=8)
        # a clipped excursion lies along the edge: its run there is much wider than the stroke
        min_run = max(3, int(np.ceil(2.0 * np.median(runw[on])))) if on.any() else 3
        ko = np.flatnonzero(on)
        vis_e = np.unique(lab_e[ko, cell[ko]])
        ey, ex = np.nonzero(lab_e)
        el = lab_e[ey, ex]
        for i in vis_e:
            if i == 0:
                continue
            m = el == i
            lft, rgt = m & (ex < ec), m & (ex >= w - ec)
            if lft.any() == rgt.any():
                continue
            xe, rr = (0.0, ey[lft]) if lft.any() else (float(w * fx), ey[rgt])
            for k in np.unique(rr):
                if parked[k]:
                    continue
                row = closed[k]
                if xe == 0.0:
                    a = int(np.flatnonzero(row[:ec])[0]); b = a
                    while b < w - 1 and row[b + 1]:
                        b += 1
                else:
                    b = w - ec + int(np.flatnonzero(row[w - ec:])[-1]); a = b
                    while a > 0 and row[a - 1]:
                        a -= 1
                if b - a + 1 >= min_run:
                    edge_x[int(k)] = xe
        yy, xx = yy * float(fy), xx * float(fx)
        n = np.bincount(ll, minlength=n_lab).astype(float)
        sy, sx = np.bincount(ll, yy, n_lab), np.bincount(ll, xx, n_lab)
        syy, sxx, sxy = np.bincount(ll, yy * yy, n_lab), np.bincount(ll, xx * xx, n_lab), np.bincount(ll, xx * yy, n_lab)
        rmin = np.full(n_lab, np.inf); rmax = np.full(n_lab, -np.inf)
        np.minimum.at(rmin, ll, yy); np.maximum.at(rmax, ll, yy)
        for i in visited:
            if n[i] < 3 or (rmax[i] - rmin[i]) / fy > max_dash_rows:
                continue
            my, mx = sy[i] / n[i], sx[i] / n[i]
            cyy, cxx, cxy = syy[i] / n[i] - my * my, sxx[i] / n[i] - mx * mx, sxy[i] / n[i] - mx * my
            lam, vec = np.linalg.eigh(np.array([[cxx, cxy], [cxy, cyy]]))
            vx, vy = vec[:, 1]
            if abs(vx) <= abs(vy):          # steeper than 45 degrees: row centres already follow it
                continue
            half = np.sqrt(3.0 * max(lam[1], 0.0))
            if 2 * half > max_dash_frac * tw * fx:
                continue
            ends = sorted([(my - half * vy, mx - half * vx), (my + half * vy, mx + half * vx)])
            flat_ends[int(i)] = tuple((r / fy, xv + fx / 2) for r, xv in ends)   # (DP row, panel x)
    keep = {int(k): float(v) for k, v in (keep or {}).items() if 0 <= int(k) < h and not parked[int(k)]}
    pts_r, pts_x = [], []
    for k in np.flatnonzero(on):
        if int(comp[k]) not in flat_ends and int(k) not in edge_x and int(k) not in keep:
            pts_r.append(float(k)); pts_x.append(float(xr[k]))
    for k, xv in keep.items():      # user pins: exact samples, whatever the ink there
        pts_r.append(float(k)); pts_x.append(xv)
    for k, xe in edge_x.items():
        on[k] = True
        pts_r.append(float(k)); pts_x.append(xe)
    for ends in flat_ends.values():
        for r, xv in ends:
            pts_r.append(float(np.clip(r, 0, h - 1))); pts_x.append(float(xv))
    if not pts_r:
        return x, on
    o = np.argsort(pts_r, kind="stable")
    pr, px = np.asarray(pts_r)[o], np.asarray(pts_x)[o]
    ks = np.arange(h, dtype=float)
    j = np.searchsorted(pr, ks, side="right")          # pr[j-1] <= k < pr[j]
    inside = (j > 0) & (j < len(pr))
    jl, jr = np.clip(j - 1, 0, len(pr) - 1), np.clip(j, 0, len(pr) - 1)
    span = pr[jr] - pr[jl]
    ok = inside & (span <= max_gap + 1) & ~parked
    t = np.where(span > 0, (ks - pr[jl]) / np.where(span > 0, span, 1), 0.0)
    xi = px[jl] + t * (px[jr] - px[jl])
    exact = (j > 0) & (pr[jl] == ks)
    # a gap the DP crosses on neutral ink (a near-vertical stretch of the curve given the
    # ``line_neutral`` cost of straight runs) and that joins the samples at both ends without a jump is the curve
    # itself: keep the DP x there. A grid column ridden through a gap does not join both ends.
    gap = ok & ~on
    if gap.any():
        pc = np.abs(cost[np.arange(h), np.clip(P, 0, ncol - 1)] - line_neutral) < 0.02
        # within one stroke width (the DP may sit on either side of a wide stroke)
        tol = max(3.0, 1.5 * fx, (float(np.median(runw[on])) + 1.0) * fx if on.any() else 0.0)
        idx = np.flatnonzero(gap)
        for g in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            g0, g1 = int(g[0]), int(g[-1])
            # the DP path itself enters and leaves the gap without a jump (a staircase holds x
            # through the gap and jumps at its end)
            joined = abs(x[g0] - x[max(g0 - 1, 0)]) <= tol and abs(x[g1] - x[min(g1 + 1, h - 1)]) <= tol
            straight = np.ptp(x[g0:g1 + 1]) <= tol      # a straight vertical run, as the neutral cost marks
            if pc[g0:g1 + 1].mean() >= 0.85 and joined and straight:
                ok[g0:g1 + 1] = False
                on[g0:g1 + 1] = True
                xr[g0:g1 + 1] = x[g0:g1 + 1]
    x = np.where(ok, xi, np.where(on & ~parked, xr, x))
    x = np.where(exact & ~parked & ~ok, px[jl], x)
    for k, xv in keep.items():
        x[k] = xv; on[k] = True
    return np.clip(x, 0, w * fx), on


def _grid_columns(share: np.ndarray, min_share: float = 0.1) -> np.ndarray:
    """Centre columns of the vertical grid lines (for :func:`refine_trace`): columns where the grid
    mask covers >= ``min_share`` of the rows; when they are evenly spaced, the same spacing carries
    on across the track (faint lines the grid removal missed lie there too)."""
    cols = np.flatnonzero(np.asarray(share) > min_share)
    if not len(cols):
        return cols
    groups = np.split(cols, np.flatnonzero(np.diff(cols) > 2) + 1)
    c = np.array([g.mean() for g in groups])
    if len(c) >= 3:
        dc = np.diff(c); sp = float(np.median(dc))
        if sp > 4 and np.all(np.abs(dc - sp) < 0.15 * sp):
            c = np.arange(c[0] - sp * np.floor(c[0] / sp), len(share), sp)
    return np.round(c).astype(int)


def _curve_body_mask(clean: np.ndarray, x, rows) -> np.ndarray:
    """Undilated own ink under the path (2 px slack), or empty on a row with no ink there."""
    clean = np.asarray(clean, bool)
    h, w = clean.shape
    body = np.zeros_like(clean)
    x = np.asarray(x, float)
    rows = np.asarray(rows, int)
    for k, c in enumerate(x):
        if not np.isfinite(c) or k >= len(rows):
            continue
        r = int(rows[k])
        if not (0 <= r < h):
            continue
        col = int(np.clip(np.floor(c), 0, w - 1))
        for d in (0, -1, 1, -2, 2):
            cc = col + d
            if 0 <= cc < w and clean[r, cc]:
                a = b = cc
                while a > 0 and clean[r, a - 1]:
                    a -= 1
                while b < w - 1 and clean[r, b + 1]:
                    b += 1
                body[r, a:b + 1] = True
                break
    return body


def _body_ink_on_depth_lines(raw: np.ndarray, clean: np.ndarray, max_frac: float = 0.3,
                             neighbour_x=None, row_of=None, x=None) -> np.ndarray:
    """On ruled depth-line bands, keep only raw ink that is a short thick piece connected to
    *this* curve's body — never the whole ruled line, and never a piece a neighbour already sits on."""
    import cv2
    from pylogdigitizer.separation import _line_bands, _along_depth_lines
    raw = np.asarray(raw, bool)
    clean = np.asarray(clean, bool)
    h, w = raw.shape
    add = np.zeros_like(raw)
    if not h or not w:
        return add
    bands = _line_bands(raw.mean(axis=1), 0.35)
    if not bands:
        return add
    vert = raw.mean(axis=0) >= 0.5
    ink = raw.copy()
    ink[:, vert] = False
    # seed from this curve's path, not every stroke on the panel (the other curve's body)
    seed = _curve_body_mask(clean, x, row_of) if x is not None and row_of is not None else clean
    add |= _along_depth_lines(ink, seed, bands, w, extra=1, max_frac=max_frac)
    if neighbour_x and row_of is not None:
        for a, b in bands:
            if not add[a:b].any():
                continue
            for nx in neighbour_x:
                if nx is None:
                    continue
                nx = np.asarray(nx, float)
                for k_i, c in enumerate(nx):
                    if not np.isfinite(c):
                        continue
                    r = int(row_of[k_i]) if k_i < len(row_of) else -1
                    if a <= r < b and 0 <= int(c) < w and add[r, int(c)]:
                        n, lab = cv2.connectedComponents(add[a:b].astype(np.uint8), connectivity=8)
                        pid = int(lab[r - a, int(c)])
                        if pid:
                            add[a:b] &= lab != pid
    return add


def _neighbour_on_run(k, a, b, neighbour_x) -> bool:
    """True when another curve's x on this row already sits on this ink run."""
    if not neighbour_x:
        return False
    for nx in neighbour_x:
        if nx is None:
            continue
        nx = np.asarray(nx, float)
        if k >= len(nx):
            continue
        c = nx[k]
        if np.isfinite(c) and a <= c <= b:
            return True
    return False


def refine_trace(T: dict, clean: np.ndarray, px_per_ft: float | None = None, grid_cols=(), reach: int = 20,
                 null_ft: float = 20.0, min_on: float = 0.2, neighbour_x=None, raw=None,
                 use_style: bool | None = None, prefer_style: str | None = None,
                 legend: list | None = None, rgb: np.ndarray | None = None) -> dict:
    """Last pass of a trace on the grid-free panel ``clean``, at full resolution (1 px):

    * each row's x goes to the middle of the curve ink there (the DP works in 2-px cells);
    * a row that cut across paper goes back onto the ink when that ink, within ``reach`` px, is the
      same stroke as the ink the trace sits on a few rows above or below (no jump to other ink);
    * where the stroke runs sideways (ink run more than twice the usual stroke width) at a turn of
      the curve (rows above and below both on one side), x goes to the far end: the tip, not the
      middle of the flat stroke. The sides are read from the path *before* this pass updates any
      row, looking past other wide-run rows to the approaching stroke, so a later
      row is not blocked by an earlier one already at the tip. A wide run is treated
      as merged with another curve only when a neighbour's x (``neighbour_x``) sits on that same
      run; without neighbour information a run wider than 0.35 of the track is left at the DP x.
    * ``raw`` (optional, the panel before grid removal): on a ruled depth line, re-include only the
      thick ink connected to this curve's own body (the path, not every stroke on the panel),
      never the whole ruled line, then apply the same tip rule.
    * "no curve here": rows in a stretch of ``null_ft`` ft where the trace is on ink in fewer than
      ``min_on`` of the rows (it only rides erased grid lines or specks) get ``T["null"]`` = True;
      their values are written as null. Riding a grid line (``grid_cols``: columns of vertical grid
      lines) dead straight (within 1 px over ~10 ft) does not count as on ink: that is a leftover of
      a faint grid line, not curve. Off-scale rows count as on the curve.
    * finally the curve is followed along its own ink as one path (:func:`follow_ink`): the x
      above only guides the way; each row reads the path, spikes are walked out and back as
      drawn, and rows the path does not reach are null.
    Returns T with x, ``null``, ``on_ink`` (rows on the path) and ``ink_path`` updated."""
    import cv2
    clean = np.asarray(clean, bool)
    if raw is not None:
        row_of = np.clip((np.asarray(T["rows"], float) - T["row0"]).astype(int),
                         0, clean.shape[0] - 1) if len(T["x"]) else None
        along = _body_ink_on_depth_lines(np.asarray(raw, bool), clean,
                                         neighbour_x=neighbour_x, row_of=row_of, x=T.get("x"))
        work = clean | along
    else:
        work = clean
    h, w = work.shape
    if not len(T["x"]) or w == 0:
        return T
    rows = np.clip((np.asarray(T["rows"], float) - T["row0"]).astype(int), 0, h - 1)
    x = np.asarray(T["x"], float).copy(); n = len(x)
    off = np.asarray(T["off_left"], bool) | np.asarray(T["off_right"], bool)
    _, lab = cv2.connectedComponents(work.astype(np.uint8), connectivity=8)

    def run_at(k, c):                       # ink run [a, b] of row k containing column c, or None
        row = work[rows[k]]
        if not (0 <= c < w and row[c]):
            return None
        a = b = c
        while a > 0 and row[a - 1]:
            a -= 1
        while b < w - 1 and row[b + 1]:
            b += 1
        return a, b

    ra, rb, on = np.zeros(n, int), np.zeros(n, int), np.zeros(n, bool)
    for k in range(n):                       # 1: the ink under the trace (2 px slack)
        if off[k] or not np.isfinite(x[k]):
            continue
        c = int(np.clip(np.floor(x[k]), 0, w - 1))
        for d in (0, -1, 1, -2, 2):
            r = run_at(k, c + d)
            if r:
                ra[k], rb[k], on[k] = r[0], r[1], True
                break
    near = 5
    for k in np.flatnonzero(~on & ~off):     # 2: cut across paper: back onto the same stroke
        if not np.isfinite(x[k]):
            continue
        nb = [j for j in range(max(0, k - near), min(n, k + near + 1)) if on[j] and np.isfinite(x[j])]
        ids = {lab[rows[j], int(np.clip(np.floor(x[j]), 0, w - 1))] for j in nb} - {0}
        if not ids:
            continue
        c = int(np.clip(np.floor(x[k]), 0, w - 1)); row = work[rows[k]]; labs = lab[rows[k]]
        for d in sorted(range(-reach, reach + 1), key=abs):
            if 0 <= c + d < w and row[c + d] and labs[c + d] in ids:
                r = run_at(k, c + d); ra[k], rb[k], on[k] = r[0], r[1], True
                break
    width = rb - ra + 1
    sw = float(np.median(width[on])) if on.any() else 1.0
    x0 = x.copy()                            # path x before this pass moves any row
    for k in np.flatnonzero(on):             # 3: middle of the ink at 1 px, or the tip of a flat turn
        a, b = int(ra[k]), int(rb[k])
        # a wide run is another curve when a neighbour already sits on it. A run wider
        # than 0.35 of the track is also left at the DP x when we have no neighbour list,
        # or when this row is a ruled depth line (the line itself is not a curve spike).
        ruled = raw is not None and 0 <= rows[k] < raw.shape[0] and float(np.asarray(raw, bool)[rows[k]].mean()) >= 0.35
        if _neighbour_on_run(k, a, b, neighbour_x) or ((b - a + 1) > 0.35 * w and (neighbour_x is None or ruled)):
            continue
        mid = (a + b + 1) / 2.0
        if b - a + 1 > 2 * sw:
            def body_x(sign):
                # skip other rows of this same wide stroke (a short peak), not a long
                # look-ahead that could pick an unrelated bend
                j = k
                for _ in range(12):
                    j += sign
                    if j < 0 or j >= n:
                        return x0[max(0, min(n - 1, k + 3 * sign))]
                    if off[j] or not on[j] or not np.isfinite(x0[j]):
                        continue
                    wj = int(rb[j]) - int(ra[j]) + 1
                    same = wj > 2 * sw and not (int(rb[j]) < a or int(ra[j]) > b)
                    if same:
                        continue
                    return x0[j]
                return x0[max(0, min(n - 1, k + 3 * sign))]
            up, dn = body_x(-1), body_x(1)
            if np.isfinite(up) and np.isfinite(dn):
                if up > mid and dn > mid:    # turn to the left: tip at the left end
                    mid = a + sw / 2.0
                elif up < mid and dn < mid:
                    mid = b + 1 - sw / 2.0
        x[k] = mid
    win = min(n, max(3, int(round(null_ft * (px_per_ft or 3.0) / max(1, T.get("fy", 1))))))
    grid = on.copy()
    if len(grid_cols):
        gc = np.asarray(sorted(grid_cols), float)
        near_line = np.abs(x[:, None] - 0.5 - gc[None, :]).min(axis=1) <= 2
        k2 = max(1, win // 4)
        mean = np.convolve(x, np.ones(2 * k2 + 1) / (2 * k2 + 1), "same")
        sd = np.sqrt(np.maximum(np.convolve(x * x, np.ones(2 * k2 + 1) / (2 * k2 + 1), "same") - mean ** 2, 0))
        grid &= ~(near_line & (sd < 1.0))
    share = np.convolve((grid | off).astype(float), np.ones(win) / win, "same")
    T = dict(T, x=x, on_ink=on, null=share < min_on)
    ruled = np.asarray(raw, bool).mean(axis=1) >= 0.35 if raw is not None and np.asarray(raw).shape == work.shape else None
    params = T.get("params") or {}
    if use_style is None:
        use_style = params.get("use_style", USE_STYLE)
    prefer_style = prefer_style or params.get("prefer_style")
    legend = legend if legend is not None else params.get("legend")
    rgb = rgb if rgb is not None else params.get("rgb")
    style_p = None
    if use_style:
        from pylogdigitizer.line_styles import style_preference_for_trace
        style_p = style_preference_for_trace(work, T.get("x"), rows, legend=legend,
                                             prefer_style=prefer_style, rgb=rgb)
    T["style_p"] = style_p
    T = follow_ink(T, work, px_per_ft, neighbour_x, ruled=ruled,
                   style=use_style, style_p=style_p, prefer_style=prefer_style)
    return apply_off_ink_null(T, ink=work)



def _stroke_width(ink: np.ndarray, rows, x) -> float:
    """Median length of the ink run under each (row, x) point: the usual stroke width."""
    h, w = ink.shape
    ws = []
    for r, c in zip(rows, x):
        if not np.isfinite(c):
            continue
        r, c = int(r), int(np.clip(np.floor(c), 0, w - 1))
        if not (0 <= r < h and ink[r, c]):
            continue
        a = b = c
        while a > 0 and ink[r, a - 1]:
            a -= 1
        while b < w - 1 and ink[r, b + 1]:
            b += 1
        ws.append(b - a + 1)
    return float(np.median(ws)) if ws else 2.0


def _sk_path(S: np.ndarray, p, q, r_lo: int, r_hi: int, allowed=None, blocked=None, cap: int = 40000,
             obj=None, oid: int = 0):
    """Shortest 8-connected path p -> q on skeleton ``S`` within rows [r_lo, r_hi]
    (``allowed``: optional set of pixels the path may use; ``blocked``: pixels it may not)."""
    from collections import deque
    if p == q:
        return [p]
    h, w = S.shape
    r_lo, r_hi = max(int(r_lo), 0), min(int(r_hi), h - 1)   # scratch fix: row window must stay inside the panel
    prev = {p: None}
    dq = deque([p])
    while dq and len(prev) < cap:
        r, c = dq.popleft()
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if not (dr or dc):
                    continue
                v = (r + dr, c + dc)
                if v in prev or not (r_lo <= v[0] <= r_hi and 0 <= v[1] < w) or not S[v]:
                    continue
                if v != q and ((allowed is not None and v not in allowed) or (blocked is not None and v in blocked)):
                    continue
                if obj is not None and v != q and obj[v] != oid:
                    continue
                prev[v] = (r, c)
                if v == q:
                    out = [v]
                    while prev[out[-1]] is not None:
                        out.append(prev[out[-1]])
                    return out[::-1]
                dq.append(v)
    return None


FOLLOW_OBJECTS = False   # off by default: no score gain in the t1123 check; soft preference for staying in one ink object at forks (see follow_ink)
USE_STYLE = True         # default ON: soft per-object line-style scores at forks (see follow_ink); never a hard limit
_DASH_PATTERNS = ("dashed", "dotted", "dash-dot")


def _requested_dash_pattern(prefer_style, legend=None) -> str | None:
    """'dashed' / 'dotted' / 'dash-dot' when that style was requested, else None."""
    if prefer_style:
        p = str(prefer_style).split()[0].lower()
        if p in _DASH_PATTERNS:
            return p
    return None


def _multi_style(style_p, ink) -> bool:
    """True when preferred-style ink and other-style ink both show up (a 2+ style track)."""
    if style_p is None:
        return False
    on = np.asarray(style_p)[np.asarray(ink, bool)]
    if on.size < 20:
        return False
    return bool((on >= 0.7).mean() > 0.05 and (on <= 0.3).mean() > 0.05)


def _measured_dash_gap(ink, style_p, legend=None, pattern: str | None = None) -> int:
    """Max jump in rows: the measured dash/dot gap from a header swatch or body chains."""
    gaps = []
    if legend:
        from pylogdigitizer.line_styles import legend_pattern
        for e in legend:
            pat = legend_pattern(e)
            if pat not in _DASH_PATTERNS:
                continue
            if pattern and pat not in _DASH_PATTERNS:
                continue
            period = float(e.get("dash_period") or 0.0)
            inkf = float(e.get("ink") if e.get("ink") is not None else 0.5)
            if period > 1:
                gaps.append(period * max(0.15, 1.0 - max(0.0, min(inkf, 0.95))))
    if style_p is not None:
        pref = (np.asarray(style_p) >= 0.55) & np.asarray(ink, bool)
        on = pref.any(axis=1)
        d = np.diff(np.r_[0, on.astype(np.int8), 0])
        starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        for a, b in zip(ends, starts[1:]):
            g = int(b - a)
            if 1 <= g <= 60:
                gaps.append(float(g))
    if not gaps:
        return 0
    med = float(np.median(gaps))
    return max(2, int(round(min(60.0, max(med, med * 1.25)))))


def follow_ink(T: dict, ink: np.ndarray, px_per_ft: float | None = None, neighbour_x=None,
               rows_mask=None, span_ft: float = 2.0, objects: bool | None = None, ruled=None,
               style: bool | None = None, style_p: np.ndarray | None = None,
               prefer_style: str | None = None, dash_gap: int | None = None) -> dict:
    """Follow the curve's own ink as one continuous path and read each row's x from that path.

    The per-row trace (``T["x"]`` where it sits on ink) only guides the way: consecutive guide
    points are joined along the centreline (skeleton) of their own ink. A side stroke that leaves
    the path and comes back within ``span_ft`` of depth (an out-and-back spike: a dead end, or a
    loop when its two arms are apart) is walked out to its far end and back, unless another
    curve's trace sits on it. Joins never cross paper: where the ink does not connect, the path
    breaks. The pen moves down with depth, so points on one pixel row are one stroke, spread over
    that row's depth in drawing order; a row reads where the pen is at that row's depth (between
    two neighbouring path pixels, so always on this curve's ink). Rows the path does not reach are
    null: no value on paper, no extrapolation. ``T["ink_path"]`` keeps the full path pieces
    (panel row, x, backup) for plotting and QC. ``rows_mask``: only these rows are followed and
    rewritten (used for the wrapped rows, read on the backup scale).
    ``objects`` (default :data:`FOLLOW_OBJECTS`): a soft preference for ink objects (connected
    pieces of the thick and the thin ink, split by stroke width): a join between guides first
    tries to stay inside one object, a fork takes the branch in the same object when it carries
    on down, and a side stroke in another object is not walked. When the object ends, the normal
    rules carry on: a change of object never stops the path (dashes, dots, crossings and wraps
    are many objects).
    ``style`` (default :data:`USE_STYLE`, on): attach a soft style likelihood to each ink object
    (``style_p``: 0–1 map, same shape as ``ink``, from header swatches or body clustering). At a
    fork the branch whose object looks more like this curve's style is tried first when the margin
    is clear; a weak or missing cue never stops the path and never excludes ink. Single-curve
    tracks pass ``style_p=None`` and are unchanged. Object preference stays at
    :data:`FOLLOW_OBJECTS` unless the caller sets ``objects`` (a wrap re-entry is a different
    ink object; turning objects on by default would drop it).
    ``ruled`` (default ``T["ruled_rows"]``): panel rows of erased depth lines. A curve crosses
    under a depth line, so two pieces that end and start on either side of such a band, at about
    the same x, are one piece; rows inside the band read the straight line between those two real
    points (on the depth line's ink). A paper gap (dotted or dashed line) is never interpolated
    across: those rows stay NaN. When a dashed or dotted style was requested and the track has
    two or more styles, a jump of at most the measured dash gap is allowed onto the next ink
    piece of the same style (depth increasing, direction roughly kept), so the path does not
    slide onto a neighbouring solid line; the jumped rows stay NaN. Single-style tracks are
    unchanged."""
    import cv2
    from pylogdigitizer.vectorize import skeletonize
    ink = np.asarray(ink, bool)
    x = np.asarray(T.get("x", []), float).copy()
    n = len(x)
    if not n or ink.size == 0:
        return T
    h, w = ink.shape
    fy = max(1, int(T.get("fy", 1) or 1))
    ypos = np.asarray(T["rows"], float) - float(T["row0"]) - 0.5      # pixel-centre row of each sample
    rows = np.clip(np.round(ypos).astype(int), 0, h - 1)
    off = np.zeros(n, bool)
    for k in ("off_left", "off_right"):
        if T.get(k) is not None:
            off |= np.asarray(T[k], bool)[:n]
    wr = np.asarray(T["wrapped"], bool)[:n] if T.get("wrapped") is not None else np.zeros(n, bool)
    if len(wr) < n:
        wr = np.pad(wr, (0, n - len(wr)))
    mask = np.ones(n, bool) if rows_mask is None else np.asarray(rows_mask, bool)[:n]
    nul = np.zeros(n, bool) if T.get("null") is None else np.asarray(T["null"], bool)[:n].copy()
    if len(nul) < n:
        nul = np.pad(nul, (0, n - len(nul)))
    ci = np.clip(np.floor(np.nan_to_num(x, nan=-1.0)).astype(int), 0, w - 1)
    guide = mask & ~off & ~nul & np.isfinite(x)
    for k in np.flatnonzero(guide):                  # guide points: on ink (2 px slack)
        guide[k] = bool(ink[rows[k], max(0, ci[k] - 2):ci[k] + 3].any())
    # kept for display only ("curve anchors" in the app): the rows on own ink that guide the path
    old_g = np.asarray(T.get("guide"), bool)[:n] if (rows_mask is not None and T.get("guide") is not None) else np.zeros(n, bool)
    if len(old_g) < n:
        old_g = np.pad(old_g, (0, n - len(old_g)))
    T["guide"] = (old_g & ~mask) | guide
    if not guide.any():
        return T
    ppf = float(px_per_ft or (T.get("params") or {}).get("px_per_ft") or 3.0)
    span = max(3, int(round(span_ft * ppf)))       # rows (1 px) a side stroke / a guide gap may span
    gap = max(2, int(round(span_ft * ppf / fy)))   # samples between two guides that may still join
    sw = _stroke_width(ink, rows[guide], x[guide])
    up = max(1, int(round(sw)))
    min_reach = max(3.0, 2.0 * sw)
    _, lab = cv2.connectedComponents(ink.astype(np.uint8), connectivity=8)
    ids = set()
    for k in np.flatnonzero(guide):
        seg = lab[rows[k], max(0, ci[k] - 2):ci[k] + 3]
        ids |= set(seg[seg > 0].tolist())
    own = np.isin(lab, list(ids))
    S = skeletonize(own)
    use_style = USE_STYLE if style is None else bool(style)
    if not use_style:
        style_p = None
    elif style_p is not None:
        style_p = np.asarray(style_p, np.float32)
        if style_p.shape != ink.shape:
            style_p = None
    params = T.get("params") or {}
    if prefer_style is None:
        prefer_style = params.get("prefer_style")
    legend = T.get("legend") if T.get("legend") is not None else params.get("legend")
    pattern = _requested_dash_pattern(prefer_style, legend)
    dash_jump = bool(pattern and _multi_style(style_p, ink))
    if dash_gap is None:
        dash_gap = int(params["dash_gap"]) if params.get("dash_gap") is not None else None
    if dash_jump and not dash_gap:
        dash_gap = _measured_dash_gap(ink, style_p, legend, pattern)
    dash_gap = int(dash_gap or 0)
    if dash_jump and style_p is not None:
        pref_ink = (style_p >= 0.55) & ink
        near = max(int(4 * sw), 8, int(0.08 * w))
        last_c = last_r = last_slope = None
        # seed from the preferred-style piece with the longest depth span, so a dotted
        # diagonal far from the DP (which often sits on the neighbouring solid) is still found
        if pref_ink.any():
            # one pass with component statistics (was: a full-panel scan per component, quadratic on dotted curves)
            nlab, plab, stats, _cen = cv2.connectedComponentsWithStats(pref_ink.astype(np.uint8), connectivity=8)
            best_span, seed, best_i = -1, None, None
            for i in range(1, nlab):
                if int(stats[i, cv2.CC_STAT_AREA]) < 2:
                    continue
                ymin = int(stats[i, cv2.CC_STAT_TOP]); span = int(stats[i, cv2.CC_STAT_HEIGHT]) - 1
                if span > best_span or (span == best_span and seed is not None and ymin < seed[0]):
                    best_span = span
                    seed = (ymin, 0.0); best_i = i
            if best_i is not None:
                sub = plab[seed[0]] == best_i
                seed = (seed[0], float(np.median(np.flatnonzero(sub))))
            if seed is not None:
                last_r, last_c, last_slope = seed[0], seed[1], 0.0
        max_hop = dash_gap + up + 1 if dash_gap else 0
        for k in np.flatnonzero(guide):
            r, c = int(rows[k]), int(ci[k])
            pred = float(c)
            if last_c is not None and last_r is not None:
                pred = last_c + float(last_slope or 0.0) * (r - last_r)
            def _hit(lo, hi, pred_x):
                lo, hi = max(0, int(lo)), min(w, int(hi))
                if hi <= lo:
                    return None
                on = pref_ink[r, lo:hi]
                if not on.any():
                    return None
                xs = np.flatnonzero(on) + lo
                return int(xs[np.argmin(np.abs(xs.astype(float) - pred_x))])
            close = last_r is None or (r - last_r) <= max_hop
            hit = _hit(pred - near, pred + near + 1, pred) if close else None
            if hit is None and close:
                hit = _hit(0, w, pred)              # preferred style may sit far from the solid
            if hit is not None:
                if last_c is not None and r > last_r:
                    last_slope = (hit - last_c) / float(r - last_r)
                last_c, last_r = float(hit), r
                ci[k] = hit
            elif float(style_p[r, min(w - 1, max(0, c))]) < 0.40:
                guide[k] = False
        if not guide.any():
            T["null"] = np.ones(n, bool)
            return T
        ids = np.unique(lab[rows[guide], ci[guide]])
        ids = ids[ids > 0]
        own = np.isin(lab, ids) & (style_p >= 0.40)
        own |= (style_p >= 0.55) & ink
        S = skeletonize(own)
    use_obj = FOLLOW_OBJECTS if objects is None else bool(objects)
    obj = None
    if use_obj:
        from pylogdigitizer.line_styles import width_layers
        heavy, light = width_layers(own)
        _, lh = cv2.connectedComponents(heavy.astype(np.uint8), connectivity=8)
        _, ll = cv2.connectedComponents(light.astype(np.uint8), connectivity=8)
        obj = np.where(heavy, lh, np.where(light, ll + lh.max(), 0)).astype(np.int32)
    # neighbour curves' positions (pixel rows -> x): side strokes they sit on are theirs
    nbr = []
    for nx in (neighbour_x or []):
        if nx is not None and len(nx):
            nbr.append(np.asarray(nx, float))

    def on_neighbour(pix) -> bool:
        for r, c in pix:
            k = int(np.clip(np.searchsorted(rows, r), 0, n - 1))
            for nx in nbr:
                if k < len(nx) and np.isfinite(nx[k]) and abs(nx[k] - (c + 0.5)) <= 2.5:
                    return True
        return False

    R = max(2, int(np.ceil(sw)) + 1)

    def snap(k):                                    # nearest skeleton pixel of the same ink piece
        r, c = int(rows[k]), int(ci[k])
        seg = lab[r, max(0, c - 2):c + 3]
        seg = seg[seg > 0]
        if not len(seg):
            return None
        g = int(seg[0])
        a, b, lo, hi = max(0, r - R), min(h, r + R + 1), max(0, c - R), min(w, c + R + 1)
        yy, xx = np.nonzero(S[a:b, lo:hi] & (lab[a:b, lo:hi] == g))
        if not len(yy):
            # after dash retarget, own may drop other-style lab; snap any same-style skeleton
            if dash_jump:
                yy, xx = np.nonzero(S[a:b, lo:hi])
            if not len(yy):
                return None
        if dash_jump and style_p is not None and len(yy):
            sc = style_p[yy + a, xx + lo]
            good = sc >= 0.55
            if good.any():
                yy, xx = yy[good], xx[good]
            elif (sc >= 0.40).any():
                yy, xx = yy[sc >= 0.40], xx[sc >= 0.40]
        d = (yy + a - r) ** 2 + (xx + lo - x[k] + 0.5) ** 2
        j = int(np.argmin(d))
        return (int(yy[j] + a), int(xx[j] + lo))

    # 1. join consecutive guides along the skeleton (pieces break where the ink does not connect)
    pieces, cur, cur_bk, last_k, first_k = [], None, None, None, None
    for k in np.flatnonzero(guide):
        s = snap(k)
        if s is None:
            continue
        joined = False
        if cur is not None and wr[k] == cur_bk and k - last_k <= gap:
            p = cur[-1]
            lo_r, hi_r = min(p[0], s[0]) - span, max(p[0], s[0]) + span
            path = None
            if obj is not None and obj[p] and obj[p] == obj[s]:
                path = _sk_path(S, p, s, lo_r, hi_r, obj=obj, oid=int(obj[p]))   # same object first
            if path is None:
                path = _sk_path(S, p, s, lo_r, hi_r)
            if path is not None and len(path) > abs(p[0] - s[0]) + abs(p[1] - s[1]) + 3 and on_neighbour(path):
                path = None                          # a detour over another curve's ink
            if path is not None and dash_jump and style_p is not None:
                sp = np.array([float(style_p[q]) for q in path], float)
                if sp.mean() < 0.45 or (sp < 0.35).mean() > 0.3:
                    path = None                      # do not ride a neighbouring solid across a dash gap
            if path is not None:
                cur.extend(path[1:])
                joined = True
        if not joined:
            if cur is not None:
                pieces.append((cur, cur_bk, first_k, last_k))
            cur, cur_bk, first_k = [s], bool(wr[k]), k
        last_k = k
    if cur is not None:
        pieces.append((cur, cur_bk, first_k, last_k))

    # 2. side strokes that leave the path and come back: out to the far end and back
    def excursions(P):
        used = set(P)
        seen = set()
        out, i = [], 0
        idx = {}
        for j, p in enumerate(P):
            idx.setdefault(p, []).append(j)
        while i < len(P):
            p = P[i]
            out.append(p)
            nxt = i + 1
            r0, c0 = p
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    q = (r0 + dr, c0 + dc)
                    if not (dr or dc) or q in used or q in seen or not (0 <= q[0] < h and 0 <= q[1] < w) or not S[q]:
                        continue
                    if obj is not None and obj[q] != obj[p]:
                        continue                        # a side stroke in another ink object
                    if style_p is not None and float(style_p[p]) - float(style_p[q]) >= 0.35:
                        continue                        # clearly another style; ambiguous cues still walk
                    # flood the side stroke within the depth band (never back through the path)
                    lo_r, hi_r = r0 - up, r0 + span
                    region, stack, exits = {q}, [q], set()
                    while stack and len(region) <= 4 * w:
                        a = stack.pop()
                        for v in _nb8(a, h, w):
                            if v in region or v in used or not S[v]:
                                continue
                            if not (lo_r <= v[0] <= hi_r):
                                exits.add(a)            # the stroke carries on past the band here
                                continue
                            region.add(v); stack.append(v)
                    seen |= region
                    if len(region) > 4 * w:
                        continue
                    # strands that carry on out of the band (a crossing line, the next stretch)
                    # are not part of the side stroke: drop each back to its junction
                    for e in exits:
                        cur, first = e, True
                        while cur in region:
                            nb = [v for v in _nb8(cur, h, w) if S[v] and (v in region or v in used)]
                            if len(nb) >= 3 and not first:
                                break
                            region.discard(cur)
                            rest = [v for v in nb if v in region]
                            if len(rest) != 1:
                                break
                            cur, first = rest[0], False
                    if not region:
                        continue
                    att = set()
                    for a in region:
                        for er in (-1, 0, 1):
                            for ec in (-1, 0, 1):
                                v = (a[0] + er, a[1] + ec)
                                if v in idx:
                                    att.update(j for j in idx[v] if j >= i)
                    B = max(att) if att else i
                    allowed = region | {p, P[B]}
                    # far end: the region pixel farthest along the stroke from both attach points
                    dA = _bfs_dist(S, p, allowed)
                    dB = dA if B == i else _bfs_dist(S, P[B], allowed)
                    best, far = -1, None
                    for v in region:
                        if v in dA and v in dB and dA[v] + dB[v] > best:
                            best, far = dA[v] + dB[v], v
                    reach = max(abs(far[1] - c0), abs(far[1] - P[B][1])) if far is not None else 0
                    if reach < min_reach:
                        continue
                    if neighbour_x is None and reach > 0.35 * w:
                        continue                        # with no neighbour list, a very wide side stroke may be another curve

                    if on_neighbour(region):
                        continue
                    go = _sk_path(S, p, far, lo_r, hi_r, allowed=allowed)
                    if go is None:
                        continue
                    if B == i:
                        out.extend(go[1:] + go[::-1][1:])
                    else:
                        back = _sk_path(S, far, P[B], lo_r, hi_r, allowed=allowed, blocked=set(go[1:-1]))
                        if back is None:
                            back = _sk_path(S, far, P[B], lo_r, hi_r, allowed=allowed)
                        if back is None:
                            continue
                        out.extend(go[1:] + back[1:-1])
                        nxt = max(nxt, B)
                        break
                else:
                    continue
                break
            i = nxt
        return out

    # 1b. past the last guide of a piece the ink may carry on (no guide there): keep following
    #     it while the way is clear, and join the next piece when it gets there
    def extend(P, nxt_pix, limit):
        P0 = P
        used = set(P)
        dmax = max(p[0] for p in P)
        cur = P[-1]
        for _ in range(4 * h):
            cand = [(cur[0] + dr, cur[1] + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                    if (dr or dc) and 0 <= cur[0] + dr < h and 0 <= cur[1] + dc < w]
            cand = [v for v in cand if S[v] and v not in used and v[0] >= dmax - up]
            if dash_jump and style_p is not None and cand:
                pref = [v for v in cand if float(style_p[v]) >= 0.40]
                if pref:
                    cand = pref
            if not cand:
                return P, None
            if len(cand) > 1 and not all(max(abs(a[0] - b[0]), abs(a[1] - b[1])) <= 1 for a in cand for b in cand):
                # a fork: the pen carries on down, so take the branch that reaches deepest
                # (side spurs come back up or stop short); no clear winner -> stop here
                deep = [_reach_depth(S, v, used, h, w, dmax + 20 * span) for v in cand]
                if obj is not None:
                    # the object the path has been in, and the object each branch mostly lies in
                    recent = np.array([obj[v] for v in P[-max(4, 3 * up):]])
                    recent = recent[recent > 0]
                    here = int(np.bincount(recent).argmax()) if len(recent) else 0
                    bobj = [_reach_depth(S, v, used, h, w, dmax + 20 * span, obj=obj)[1] for v in cand]
                    same = [j for j, b in enumerate(bobj) if here and b == here]
                    if len(same) == 1 and deep[same[0]] > dmax:
                        cand = [cand[same[0]]]          # stay in this ink object while it carries on
                        deep = None
                    elif style_p is not None and len(cand) > 1:
                        sc = []
                        for v, b in zip(cand, bobj):
                            if b and b > 0:
                                m = style_p[obj == b]
                                sc.append(float(m.mean()) if m.size else float(style_p[v]))
                            else:
                                sc.append(float(style_p[v]))
                        j = int(np.argmax(sc))
                        rest = max((sc[k] for k in range(len(sc)) if k != j), default=0.0)
                        if (sc[j] - rest) >= 0.20 and deep[j] > dmax:
                            cand = [cand[j]]            # soft: only when the style margin is clear
                            deep = None
                if deep is not None and style_p is not None and len(cand) > 1:
                    sc = [float(style_p[v]) for v in cand]
                    j = int(np.argmax(sc))
                    rest = max((sc[k] for k in range(len(sc)) if k != j), default=0.0)
                    if (sc[j] - rest) >= 0.20 and deep[j] > dmax:
                        cand = [cand[j]]
                        deep = None
                if deep is not None:
                    order = np.argsort(deep)[::-1]
                    if deep[order[0]] <= dmax or deep[order[0]] - deep[order[1]] < up:
                        return P, None
                    cand = [cand[order[0]]]
            v = min(cand, key=lambda v: abs(v[0] - cur[0]) + abs(v[1] - cur[1]))
            if on_neighbour([v]):
                return P, None
            if dash_jump and style_p is not None and float(style_p[v]) < 0.40:
                return P, None                       # stop rather than slide onto a solid neighbour
            if v in nxt_pix:
                return P + [v], nxt_pix[v]
            if v[0] > limit:
                return P0, None                         # runs on past the next guide: not this curve's way
            P = P + [v]
            used.add(v)
            dmax = max(dmax, v[0])
            cur = v
        return P, None

    merged = []
    i = 0
    while i < len(pieces):
        P, bk, kf, kl = pieces[i]
        while True:
            nxt = pieces[i + 1] if i + 1 < len(pieces) and pieces[i + 1][1] == bk else None
            nxt_pix = {p: j for j, p in enumerate(nxt[0])} if nxt is not None else {}
            limit = pieces[i + 1][0][0][0] if i + 1 < len(pieces) else h
            P, j = extend(P, nxt_pix, limit)
            if j is None:
                break
            P = P + nxt[0][j + 1:]
            kl = nxt[3]
            i += 1
        # the skeleton stops about half a stroke short of a line end: the end guides (on ink)
        # close the piece when they lie past it
        if rows[kf] < P[0][0] and abs(ci[kf] - P[0][1]) <= R:
            P = [(int(rows[kf]), int(ci[kf]))] + P
        if rows[kl] > max(p[0] for p in P) and abs(ci[kl] - P[-1][1]) <= R:
            P = P + [(int(rows[kl]), int(ci[kl]))]
        merged.append((P, bk))
        i += 1
    pieces = merged
    # 1c. join pieces across an erased depth line (only ruled rows between, about the same x)
    if ruled is None and T.get("ruled_rows") is not None and len(T["ruled_rows"]) == h:
        ruled = T["ruled_rows"]
    if ruled is not None and len(pieces) > 1:
        ruled = np.asarray(ruled, bool)
        joined = [pieces[0]]
        for P, bk in pieces[1:]:
            Q, qb = joined[-1]
            a, b = Q[-1], P[0]
            if (qb == bk and 1 < b[0] - a[0] <= up + 4 and abs(b[1] - a[1]) <= max(2 * sw, 4)
                    and ruled[a[0] + 1:b[0]].all()):
                joined[-1] = (Q + P, bk)
            else:
                joined.append((P, bk))
        pieces = joined
    if dash_jump and style_p is not None and dash_gap > 0:
        def _dash_slope(P, n=6):
            if len(P) < 2:
                return 0.0
            a, b = P[max(0, len(P) - n)], P[-1]
            dr = b[0] - a[0]
            return (b[1] - a[1]) / dr if dr else 0.0

        def _next_dash(end, slope, used, hi_r, x_tol):
            r0, c0 = end
            for r in range(r0 + 2, min(h, hi_r + 1)):
                pred = c0 + slope * (r - r0)
                lo, hi_c = max(0, int(round(pred - x_tol))), min(w, int(round(pred + x_tol)) + 1)
                mask = (style_p[r, lo:hi_c] >= 0.55) & ink[r, lo:hi_c]
                xs = np.flatnonzero(S[r, lo:hi_c] & mask)
                if not len(xs):
                    xs = np.flatnonzero(mask)
                for c in xs + lo:
                    q = (int(r), int(c))
                    if q in used:
                        continue
                    if S[q]:
                        return q
                    a, b, l2, h2 = max(0, r - R), min(h, r + R + 1), max(0, c - R), min(w, c + R + 1)
                    yy, xx = np.nonzero(S[a:b, l2:h2] & (style_p[a:b, l2:h2] >= 0.55))
                    if not len(yy):
                        continue
                    j = int(np.argmin((yy + a - r) ** 2 + (xx + l2 - c) ** 2))
                    s = (int(yy[j] + a), int(xx[j] + l2))
                    if s not in used:
                        return s
                    return q
            return None

        def _walk_dash(start, used, limit):
            P, cur = [start], start
            seen = set(used)
            seen.add(start)
            dmax = start[0]
            for _ in range(4 * h):
                cand = [(cur[0] + dr, cur[1] + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                        if (dr or dc) and 0 <= cur[0] + dr < h and 0 <= cur[1] + dc < w]
                cand = [v for v in cand if S[v] and v not in seen and v[0] >= dmax - up
                        and float(style_p[v]) >= 0.40]
                if not cand:
                    break
                if len(cand) > 1 and not all(max(abs(a[0] - b[0]), abs(a[1] - b[1])) <= 1
                                             for a in cand for b in cand):
                    deep = [_reach_depth(S, v, seen, h, w, dmax + 20 * span) for v in cand]
                    order = np.argsort(deep)[::-1]
                    if deep[order[0]] <= dmax:
                        break
                    cand = [cand[order[0]]]
                v = min(cand, key=lambda v: abs(v[0] - cur[0]) + abs(v[1] - cur[1]))
                if v[0] >= limit:
                    break
                P.append(v)
                seen.add(v)
                dmax = max(dmax, v[0])
                cur = v
            return P

        def _close_dash_ends(P, used):
            """Skeleton shrinks ~half a stroke at each end: grow the piece back to same-style ink."""
            def step(r, c, dr):
                rr = r + dr
                if not (0 <= rr < h):
                    return None
                lo, hi_c = max(0, c - R), min(w, c + R + 1)
                on = ink[rr, lo:hi_c] & (style_p[rr, lo:hi_c] >= 0.55)
                if not on.any():
                    return None
                xs = np.flatnonzero(on) + lo
                q = (int(rr), int(xs[np.argmin(np.abs(xs.astype(float) - c))]))
                if q in used and q not in P:
                    return None
                return q
            head, cur = [], P[0]
            for _ in range(up + 1):
                q = step(cur[0], cur[1], -1)
                if q is None:
                    break
                head.append(q); cur = q
            tail, cur = [], P[-1]
            for _ in range(up + 1):
                q = step(cur[0], cur[1], 1)
                if q is None:
                    break
                tail.append(q); cur = q
            P2 = head[::-1] + list(P) + tail
            used.update(P2)
            return P2

        used = set()
        for P, _bk in pieces:
            used.update(P)
        x_tol = max(4 * sw, 8, int(0.06 * w))
        jumped = set()
        for _round in range(h):
            added = False
            for P, bk in list(pieces):
                end = P[-1]
                if end in jumped:
                    continue
                nxt_row = h
                for Q, qb in pieces:
                    if qb == bk and Q[0][0] > end[0]:
                        nxt_row = min(nxt_row, Q[0][0])
                # paper gap is dash_gap rows; add a stroke so the search reaches the next dash's ink/skeleton
                found = _next_dash(end, _dash_slope(P), used,
                                   min(end[0] + dash_gap + up + 1, nxt_row - 1, h - 1), x_tol)
                if found is None:
                    jumped.add(end)
                    continue
                Pnew = _close_dash_ends(_walk_dash(found, used, nxt_row), used)
                if len(Pnew) < 1:
                    jumped.add(end)
                    continue
                used.update(Pnew)
                jumped.add(end)
                pieces.append((Pnew, bk))
                added = True
            if not added:
                break
        pieces.sort(key=lambda pb: (int(pb[1]), pb[0][0][0], pb[0][0][1]))
    pieces = [(excursions(P), bk) for P, bk in pieces]

    # 3. read each row from the path: pen depth never goes back up; one pixel row = one stroke
    cover = np.zeros(n, np.int16)
    who = np.full(n, -1)
    newx = x.copy()
    keep_pieces = []
    for pi, (P, bk) in enumerate(pieces):
        rr = np.array([p[0] for p in P], float)
        cc = np.array([p[1] for p in P], float) + 0.5
        D = np.maximum.accumulate(rr)
        t = D.copy()
        st = np.flatnonzero(np.r_[True, np.diff(D) != 0])
        for a, b in zip(st, np.r_[st[1:], len(D)]):
            m = b - a
            if m > 1:
                t[a:b] = D[a] - 0.5 + (np.arange(m) + 0.5) / m
        keep_pieces.append(dict(r=rr, x=cc, t=t, backup=bool(bk)))
        ks = np.flatnonzero(mask & (wr == bk) & ~off & (ypos >= t[0] - 1e-9) & (ypos <= t[-1] + 1e-9))
        if not len(ks):
            continue
        newx[ks] = np.interp(ypos[ks], t, cc)
        cover[ks] += 1
        who[ks] = pi
    got = cover == 1
    brk = got & np.r_[False, got[:-1]] & (who != np.r_[-1, who[:-1]])   # a new piece starts here
    got &= ~brk
    bridged = np.zeros(n, bool)
    if ruled is not None:
        rr_ = np.asarray(ruled, bool)
        bridged = got & rr_[rows] & ~np.array([ink[rows[k], max(0, int(newx[k]) - 2):int(newx[k]) + 3].any()
                                                if np.isfinite(newx[k]) else False for k in range(n)])
    sel = mask & ~off
    x = np.where(sel & got, newx, x)
    on = np.asarray(T.get("on_ink", np.zeros(n, bool)), bool)[:n].copy()
    if len(on) < n:
        on = np.pad(on, (0, n - len(on)))
    on = np.where(sel, got, on)
    nul = np.where(sel, nul | ~got, nul)
    old = [p for p in (T.get("ink_path") or []) if not p["backup"]] if rows_mask is not None else []
    br = np.asarray(T.get("bridged", np.zeros(n, bool)), bool)[:n]
    if len(br) < n:
        br = np.pad(br, (0, n - len(br)))
    br = np.where(sel, bridged, br)
    return dict(T, x=x, on_ink=on, null=nul, ink_path=old + keep_pieces, bridged=br)


def ink_path_lines(T: dict, tol: float = 1.5, simplify: float = 0.6) -> list[dict]:
    """The curve as drawn: polylines (``rows``, ``x``, ``backup``) in ``T``'s own row / panel-x
    coordinates, for plotting (``src``: "path" or "rows").

    Built from the traced ink path (``T["ink_path"]``, main and backup-scale pieces), so loops,
    flat strokes and spike tips show as the pen drew them. A line breaks where the path breaks,
    and over every null row (no value: the gap stays visible). A row whose value no longer comes
    from the path (moved by a pin or a guide, more than ``tol`` px from the path there) is drawn
    from the row values instead. Without a path the row values are drawn, broken at null rows.
    ``simplify``: max px a point may be dropped by (Douglas-Peucker; 0 keeps every pixel)."""
    x = np.asarray(T.get("x", []), float)
    n = len(x)
    if not n:
        return []
    ypos = np.asarray(T["rows"], float) - float(T.get("row0", 0)) - 0.5
    row0 = float(T.get("row0", 0))
    nul = np.zeros(n, bool) if T.get("null") is None else np.asarray(T["null"], bool)[:n]
    if len(nul) < n:
        nul = np.pad(nul, (0, n - len(nul)))
    wr = np.zeros(n, bool) if T.get("wrapped") is None else np.asarray(T["wrapped"], bool)[:n]
    if len(wr) < n:
        wr = np.pad(wr, (0, n - len(wr)))
    good = np.isfinite(x) & ~nul
    out, covered = [], np.zeros(n, bool)

    def add(rr, xx, bk, src):
        if len(rr) < 2:
            return
        pts = np.c_[xx, rr].astype(np.float32)
        if simplify > 0 and len(pts) > 2:
            import cv2
            pts = cv2.approxPolyDP(pts.reshape(-1, 1, 2), simplify, False).reshape(-1, 2)
        out.append(dict(rows=pts[:, 1].astype(float), x=pts[:, 0].astype(float), backup=bool(bk), src=src))

    half = (ypos[1] - ypos[0]) / 2 if n > 1 else 0.5
    for pc in (T.get("ink_path") or []):
        t, cx = np.asarray(pc["t"], float), np.asarray(pc["x"], float)
        pr = np.asarray(pc["r"], float)            # the pixel row actually drawn (t is the pen depth)
        if len(t) < 2:
            continue
        bk = bool(pc.get("backup"))
        # rows this piece reads (same rule the values came from) and whether they still match it
        ks = np.flatnonzero((ypos >= t[0] - 1e-9) & (ypos <= t[-1] + 1e-9) & (wr == bk))
        ok_row = np.zeros(n, bool)
        if len(ks):
            ok_row[ks] = good[ks] & (np.abs(np.interp(ypos[ks], t, cx) - x[ks]) <= tol)
            covered[ks[ok_row[ks]]] = True
        # each path point sits in the row whose sample interval holds its depth
        k = np.clip(np.searchsorted(ypos - half, t, side="right") - 1, 0, n - 1)
        keep = ok_row[k]
        for a, b in _runs_of(keep):
            add(pr[a:b] + row0 + 0.5, cx[a:b], bk, "path")
    rest = good & ~covered            # row values not on any path piece (none traced, or user-edited)
    rows = np.asarray(T["rows"], float)
    for bk in (False, True):
        for a, b in _runs_of(rest & (wr == bk)):
            add(rows[a:b], x[a:b], bk, "rows")
    return out


def _nb8(a, h: int, w: int):
    r, c = a
    return [(r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
            if (dr or dc) and 0 <= r + dr < h and 0 <= c + dc < w]


def _reach_depth(S: np.ndarray, p, used, h: int, w: int, stop: int, cap: int = 5000, obj=None):
    """Deepest row reachable from ``p`` along skeleton ``S`` without passing ``used`` (bounded);
    with ``obj`` also the ink object most of that branch lies in."""
    seen, stack, deep = {p}, [p], p[0]
    while stack and len(seen) < cap:
        a = stack.pop()
        deep = max(deep, a[0])
        if deep >= stop:
            break
        for v in _nb8(a, h, w):
            if v not in seen and v not in used and S[v]:
                seen.add(v); stack.append(v)
    if obj is None:
        return deep
    ids = np.array([obj[v] for v in seen])
    ids = ids[ids > 0]
    return deep, (int(np.bincount(ids).argmax()) if len(ids) else 0)


def _bfs_dist(S: np.ndarray, p, allowed) -> dict:
    """Steps from ``p`` to every pixel of ``allowed`` along skeleton ``S`` (8-connected)."""
    from collections import deque
    dist = {p: 0}
    dq = deque([p])
    while dq:
        a = dq.popleft()
        for er in (-1, 0, 1):
            for ec in (-1, 0, 1):
                v = (a[0] + er, a[1] + ec)
                if v in dist or v not in allowed:
                    continue
                dist[v] = dist[a] + 1
                dq.append(v)
    return dist


WRAP_TOL_DIV = 0.5     # wrap continuity: 0.5 small grid division (1/10 of the track width); adjustable


def wrap_continuity(T: dict, width: float, wrap: str, tol_div: float = WRAP_TOL_DIV,
                    px_per_ft: float | None = None, gap_ft: float = 2.0) -> dict:
    """Null a wrapped stretch (``T["wrapped"]``) that does not join the main-scale curve.

    At each edge crossing, the last point before the curve leaves the track and the first point
    after it reappears at the opposite edge (from the drawn ink path when present: its point
    nearest that edge within ``gap_ft``, else the row values) are compared on the same
    (unwrapped) scale; they must
    differ by no more than ``tol_div`` small grid divisions (one division = 1/10 of the track
    width). Otherwise the wrapped stretch is taken as the wrong line and its rows are null.
    A crossing with no point within ``gap_ft`` on one side cannot be checked (those rows are
    more than the LAS gap apart, so no value is interpolated across it anyway)."""
    if T.get("wrapped") is None or wrap not in ("right", "left"):
        return T
    wr = np.asarray(T["wrapped"], bool)
    if not wr.any():
        return T
    x = np.asarray(T["x"], float)
    n = len(x)
    nul = np.zeros(n, bool) if T.get("null") is None else np.asarray(T["null"], bool)[:n].copy()
    off = np.zeros(n, bool)
    for k in ("off_left", "off_right"):
        if T.get(k) is not None:
            off |= np.asarray(T[k], bool)[:n]
    ok = np.isfinite(x) & ~nul & ~off
    fy = max(1, int(T.get("fy", 1) or 1))
    ppf = float(px_per_ft or (T.get("params") or {}).get("px_per_ft") or 3.0)
    gap = max(2, int(round(gap_ft * ppf / fy)))
    shift = float(width) if wrap == "right" else -float(width)
    tol = float(tol_div) * float(width) / 10.0
    ypos = np.asarray(T["rows"], float) - float(T.get("row0", 0)) - 0.5 if T.get("rows") is not None else np.arange(n, dtype=float)
    pieces = T.get("ink_path") or []

    def edge_point(backup, t0, t1, toward):
        """Path point on that scale between depths t0..t1 closest to the edge (``toward`` = +1
        right edge, -1 left edge): where the pen leaves or re-enters the track."""
        best = None
        for pc in pieces:
            if bool(pc["backup"]) != backup:
                continue
            t, xx = np.asarray(pc["t"], float), np.asarray(pc["x"], float)
            m = (t >= t0) & (t <= t1)
            if m.any():
                v = float(np.max(xx[m] * toward)) * toward
                if best is None or v * toward > best * toward:
                    best = v
        return best

    out_dir = 1.0 if wrap == "right" else -1.0      # the main-scale curve leaves on this side
    bad = []
    for p, q in _runs_of(wr):
        inside = [j for j in range(p, q) if ok[j]]
        if not inside:
            continue
        before = [j for j in range(max(0, p - gap), p) if ok[j] and not wr[j]]
        after = [j for j in range(q, min(n, q + gap)) if ok[j] and not wr[j]]
        fail = False
        if before:      # leaving the main scale: exit point vs the first point after re-entry
            a = edge_point(False, ypos[before[-1]] - gap, ypos[inside[0]] + 0.5, out_dir)
            b = edge_point(True, ypos[before[-1]] - 0.5, ypos[inside[0]] + gap, -out_dir)
            a = x[before[-1]] if a is None else a
            b = x[inside[0]] if b is None else b
            fail = abs(b + shift - a) > tol
        if after and not fail:   # coming back: last wrapped point vs the main-scale re-entry
            a = edge_point(True, ypos[inside[-1]] - gap, ypos[after[0]] + 0.5, -out_dir)
            b = edge_point(False, ypos[inside[-1]] - 0.5, ypos[after[0]] + gap, out_dir)
            a = x[inside[-1]] if a is None else a
            b = x[after[0]] if b is None else b
            # only an edge-to-edge return is checked. A curve that comes back onto the main
            # scale mid-track (the value is on scale again) is not a failed edge crossing.
            edge = float(width) if wrap == "right" else 0.0
            if abs(float(b) - edge) <= max(tol, float(width) / 10.0):
                fail = abs(a + shift - b) > tol
        if fail:
            bad.append((p, q))
    for p, q in bad:
        nul[p:q] = True
    return dict(T, null=nul, wrap_breaks=bad)


def finish_trace(cost: np.ndarray, path_padded: np.ndarray, row0: int, fy: int, fx: int, pad: int,
                 edge_frac: float = 0.02, centreline: bool = True, line_neutral: float = 0.85,
                 min_cost_centre: bool = True, keep: dict | None = None, track_w: int | None = None) -> dict:
    """DP path in padded cost columns -> trace dict (rows, x, conf, off_left/right, ...).
    Shared by :func:`trace_track` and the assisted re-trace (``assisted_tracing``).
    ``centreline``: x follows the ink centre and gaps are joined straight (:func:`ink_centreline`)
    so the path can continue; paper rows in a dotted or dashed gap are marked ``null`` /
    ``on_ink`` so output values there are NaN (no invented value on blank paper).
    ``line_neutral`` / ``min_cost_centre`` / ``keep`` go to :func:`ink_centreline` (``keep``: user pins,
    {DP row: panel x}, kept exactly). ``path`` / ``path_padded`` keep the raw DP cells (anchors and
    local re-traces use them)."""
    path_padded = np.asarray(path_padded, np.int32)
    conf = confidence(cost, path_padded)
    wcols = cost.shape[1] - 2 * pad
    e = max(1, int(round(edge_frac * wcols)))
    off_left = (path_padded < pad + e)
    off_right = (path_padded >= cost.shape[1] - pad - e)
    path = np.clip(path_padded - pad, 0, wcols - 1)
    rows = row0 + np.arange(len(path)) * fy + fy / 2
    on = None
    if centreline:
        x, on = ink_centreline(cost, path_padded, pad, fx, fy, edge_frac=edge_frac, line_neutral=line_neutral,
                              min_cost_centre=min_cost_centre, keep=keep, track_w=track_w)
        # rows the centreline puts on (or past) a track edge are off-scale like a parked path
        off_left |= x <= e * fx
        off_right |= x >= (wcols - e) * fx
    else:
        x = path * fx + fx / 2
    conf[off_left | off_right] = np.minimum(conf[off_left | off_right], 0.5)
    T = dict(rows=rows, x=x, conf=conf, cost=cost, path=path, fy=fy, fx=fx,
             off_left=off_left, off_right=off_right, path_padded=path_padded, pad=pad, row0=row0)
    if on is not None:
        T["on_ink"] = on
        apply_off_ink_null(T)
    return T
