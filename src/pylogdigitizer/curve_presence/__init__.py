# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Detect depth intervals where a curve is actually drawn on a track panel.

A sheet can hold long blank stretches (no log, a break, worn paper) and printed
text, headers or legends inside a section. Tracing the whole section in one go
then follows grid, noise or lettering through those gaps, and that path can drag
the line even where the curve later returns. This module finds the present
intervals from the scan itself (segmenter curve-class pixels, with a non-grid
ink fallback) and treats printed text / header / legend blocks as gaps. A
reference LAS is never used.

Each present interval is then traced on its own, start to end. Gaps are not
traced at all (NaN in the LAS). There is never one continuous line across the
whole section.
"""
from __future__ import annotations

import numpy as np

# General defaults in feet (converted to pixels with px_per_ft). Not per-scan.
SMOOTH_FT = 5.0          # rolling window on the per-row score
MIN_GAP_FT = 20.0        # empty stretches shorter than this stay present (dashes, brief fades)
MIN_PRESENT_FT = 15.0    # isolated islands shorter than this are dropped (specks, stamps)
P_MAX_THRESH = 0.50      # a row is present when max P(curve) (smoothed) is at least this
STROKE_THRESH = 0.20     # fallback when the segmenter is off: non-grid 7-px stroke score
FALLBACK_PX_PER_FT = 3.0 # used only when the depth map is not yet known
# Printed header / legend / text blocks inside a section (not a curve)
PRINT_VGRID_MAX = 0.55   # residual vertical-grid strength below this can be a print block
PRINT_TEXT_MIN = 0.08    # mean P(text) in the window (grids can leak a little text class)
PRINT_BAR_MIN = 0.06     # fraction of rows that are thick wide bars
PRINT_MIN_FT = 12.0      # shortest print block we keep
PRINT_CLOSE_FT = 25.0    # close short holes inside a print block (title then a gap then more title)
BAR_FRAC = 0.40          # a wide bar covers at least this share of the track width
BAR_THICK_PX = 4         # ...and is at least this many rows thick (not a hairline grid)


def ink_mask(panel: np.ndarray) -> np.ndarray:
    """Boolean ink (True = dark) from a rectified track panel of any usual dtype."""
    a = np.asarray(panel)
    if a.dtype == bool:
        return a
    if a.size == 0:
        return np.zeros(a.shape, bool)
    # 0/1 masks (bool, float, or uint8) are ink when > 0
    if a.max() <= 1:
        return a.astype(bool)
    if np.issubdtype(a.dtype, np.floating) and a.max() <= 1.5:
        return a > 0.5
    if a.mean() > 127:
        return a < 200
    return a > 20


def non_grid_stroke(ink: np.ndarray, blob: int = 7) -> np.ndarray:
    """Per-row 0–1 score: solidness of the darkest short blob after dropping obvious grid lines."""
    ink = np.asarray(ink, np.float32)
    if ink.ndim != 2 or ink.size == 0:
        return np.zeros(ink.shape[:1], np.float32)
    H, W = ink.shape
    col_frac, row_frac = ink.mean(0), ink.mean(1)
    vgrid = col_frac >= max(0.25, 1.5 * float(np.median(col_frac)))
    hgrid = row_frac >= max(0.25, 1.5 * float(np.median(row_frac)))
    residual = ink.copy()
    residual[:, vgrid] = 0
    residual[hgrid] = 0
    k = int(max(1, min(blob, W)))
    ker = np.ones(k, np.float32)
    conv = np.apply_along_axis(lambda r: np.convolve(r, ker, "same"), 1, residual)
    return (conv.max(1) / k).astype(np.float32)


def _smooth(y: np.ndarray, win: int) -> np.ndarray:
    w = max(1, int(win))
    if w % 2 == 0:
        w += 1
    if w <= 1 or len(y) == 0:
        return np.asarray(y, float)
    k = np.ones(w, float) / w
    return np.convolve(np.asarray(y, float), k, "same")


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    m = np.asarray(mask, bool)
    out, i, n = [], 0, len(m)
    while i < n:
        if not m[i]:
            i += 1
            continue
        j = i
        while j < n and m[j]:
            j += 1
        out.append((i, j - 1))
        i = j
    return out


def close_and_drop(mask: np.ndarray, min_gap: int, min_keep: int) -> list[tuple[int, int]]:
    """Merge present runs separated by fewer than ``min_gap`` rows; drop runs shorter than ``min_keep``."""
    runs = _runs(mask)
    if not runs:
        return []
    merged = [list(runs[0])]
    for a, b in runs[1:]:
        if a - merged[-1][1] - 1 < int(min_gap):
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(int(a), int(b)) for a, b in merged if (b - a + 1) >= int(min_keep)]


def _px_per_ft(px_per_ft: float | None) -> float:
    p = float(px_per_ft) if px_per_ft and px_per_ft > 0 else FALLBACK_PX_PER_FT
    return p


def wide_bar_rows(ink: np.ndarray, min_frac: float = BAR_FRAC, min_thick: int = BAR_THICK_PX) -> np.ndarray:
    """Rows that belong to a thick, track-spanning bar (header/legend lines, not a hairline grid).

    A one-sided wrap that only inks half the track is not a bar: both halves of the
    row have to be inked. Hairline grid lines (thinner than ``min_thick``) are ignored.
    """
    ink = np.asarray(ink, np.float32)
    if ink.ndim != 2 or ink.size == 0:
        return np.zeros(ink.shape[:1], bool)
    H, W = ink.shape
    row_frac = ink.mean(1)
    mid = max(1, W // 2)
    left, right = ink[:, :mid].mean(1), ink[:, mid:].mean(1)
    # both sides inked so a wrap parked on one edge is not treated as a legend bar
    row_ok = (row_frac >= min_frac) & (left >= min_frac * 0.7) & (right >= min_frac * 0.7)
    thick = np.zeros(H, bool)
    i = 0
    while i < H:
        if not row_ok[i]:
            i += 1
            continue
        j = i
        while j < H and row_ok[j]:
            j += 1
        if j - i >= min_thick:
            thick[i:j] = True
        i = j
    return thick


def residual_vgrid_strength(ink: np.ndarray, px_per_ft: float | None = None,
                            window_ft: float = 30.0, edge: int = 8) -> np.ndarray:
    """How clearly a regular vertical depth-grid continues, after wide horizontal bars are removed.

    Low values mark a stretch with no depth grid (a printed header or legend). The log body
    is high because the vertical grid columns remain once the bars are taken out.
    """
    ink = np.asarray(ink, np.float32)
    H, W = ink.shape
    if H == 0 or W == 0:
        return np.zeros(H, np.float32)
    row_frac = ink.mean(1)
    residual = ink.copy()
    residual[row_frac >= BAR_FRAC] = 0
    ppf = _px_per_ft(px_per_ft)
    win = max(3, int(round(window_ft * ppf)))
    half = win // 2
    e = min(edge, max(0, W // 4))
    inner = residual[:, e:W - e] if W > 2 * e else residual
    cs = np.cumsum(inner, axis=0, dtype=np.float64)
    cs = np.vstack([np.zeros((1, cs.shape[1]), np.float64), cs])
    strength = np.zeros(H, np.float32)
    # Mean of the strongest vertical-grid columns. k follows the track width so a
    # narrow track with three or four grid lines is not diluted by weaker columns
    # (a fixed top-8 would then look like a print block). Need at least two
    # strong columns; a lone dark rule is not a depth grid.
    k = max(2, min(8, inner.shape[1] // 30))
    for i in range(H):
        a, b = max(0, i - half), min(H, i + half + 1)
        cf = (cs[b] - cs[a]) / max(b - a, 1)
        top = np.sort(cf)[-k:]
        peak = float(top[-1]) if len(top) else 0.0
        kept = top[top >= max(0.20, 0.4 * peak)]
        strength[i] = float(kept.mean()) if len(kept) >= 2 else 0.0
    return strength


def _curve_and_text(class_probs: np.ndarray | None, H: int, W: int):
    """Per-row mean P(text) and max P(curve) from a (C,H,W) segmenter tensor, or zeros."""
    if class_probs is None:
        return np.zeros(H, float), np.zeros(H, float)
    p = np.asarray(class_probs, float)
    if p.ndim == 2:          # already P(curve) only, H x W (or a lone H vector)
        if p.shape[0] != H and p.size == H:
            return np.zeros(H, float), p.reshape(H).astype(float)
        return np.zeros(H, float), p.max(axis=1).astype(float)
    # (C,H,W); bundled model is paper, grid, curve, text
    text = p[3].mean(axis=1) if p.shape[0] >= 4 else np.zeros(H, float)
    # any class whose name starts with curve: for the 4-class model, index 2
    curve = p[2] if p.shape[0] >= 3 else p[-1]
    return np.asarray(text, float), curve.max(axis=1).astype(float)


def print_block_intervals(panel: np.ndarray, class_probs: np.ndarray | None = None,
                          px_per_ft: float | None = None,
                          vgrid_max: float = PRINT_VGRID_MAX, text_min: float = PRINT_TEXT_MIN,
                          bar_min: float = PRINT_BAR_MIN, min_ft: float = PRINT_MIN_FT,
                          close_ft: float = PRINT_CLOSE_FT) -> list[tuple[int, int]]:
    """Panel-relative intervals that look like printed text, a mid-section header, or a legend.

    A stretch is a print block when the regular vertical depth-grid is weak (after taking
    out wide horizontal bars) and there is either segmenter text or a cluster of thick
    track-spanning bars. Ends are trimmed where a real curve and the depth grid resume.
    A reference LAS is never used.
    """
    ink = ink_mask(panel).astype(np.float32)
    H, W = ink.shape
    if H == 0:
        return []
    ppf = _px_per_ft(px_per_ft)
    vstr = residual_vgrid_strength(ink, ppf)
    thick = wide_bar_rows(ink)
    thick_den = _smooth(thick.astype(float), int(round(30 * ppf)))
    text, cmax = _curve_and_text(class_probs, H, W)
    text_sm = _smooth(text, int(round(SMOOTH_FT * ppf)))
    cmax_sm = _smooth(cmax, int(round(SMOOTH_FT * ppf)))
    def _fit(y):
        y = np.asarray(y, float)
        if len(y) == H:
            return y
        out = np.zeros(H, float)
        n = min(H, len(y))
        out[:n] = y[:n]
        return out
    vstr, thick_den, text_sm, cmax_sm = map(_fit, (vstr, thick_den, text_sm, cmax_sm))
    # A stretch with a strong curve class is not a print block, even if the vertical
    # depth-grid looks weak (a slightly crooked sheet, or a narrow track). Header
    # lettering can briefly look like a curve; those rows are still cut when text or
    # thick bars are present and P(curve) stays low.
    body = (cmax_sm > 0.85) & (thick_den < 0.10)
    cand = (vstr < vgrid_max) & ((text_sm >= text_min) | (thick_den >= bar_min)) & (cmax_sm < 0.85)
    ivs = close_and_drop(cand, int(round(close_ft * ppf)), int(round(min_ft * ppf)))
    out = []
    for a, b in ivs:
        while a < b and body[a]:
            a += 1
        while b > a and body[b]:
            b -= 1
        if (b - a + 1) >= int(round(min_ft * ppf)):
            out.append((int(a), int(b)))
    return out


def subtract_intervals(present: list[tuple[int, int]], gaps: list[tuple[int, int]],
                       min_keep: int = 1) -> list[tuple[int, int]]:
    """Cut ``gaps`` out of ``present`` and drop pieces shorter than ``min_keep``."""
    if not gaps:
        return list(present)
    out = []
    for a, b in present:
        pieces = [(a, b)]
        for g0, g1 in gaps:
            nxt = []
            for p0, p1 in pieces:
                if g1 < p0 or g0 > p1:
                    nxt.append((p0, p1))
                    continue
                if g0 > p0:
                    nxt.append((p0, min(p1, g0 - 1)))
                if g1 < p1:
                    nxt.append((max(p0, g1 + 1), p1))
            pieces = nxt
        for p0, p1 in pieces:
            if p1 - p0 + 1 >= min_keep:
                out.append((int(p0), int(p1)))
    return out


def _segment_panel(ink: np.ndarray):
    """Run the bundled segmenter once; returns (C,H,W) or None."""
    try:
        from pylogdigitizer.scan_segmenter import curve_probability, default_model, segment_scan
        return segment_scan(np.asarray(ink, bool), default_model())
    except Exception:
        return None


def present_score(panel: np.ndarray, curve_prob: np.ndarray | None = None,
                  use_segmenter: bool = True) -> tuple[np.ndarray, str, np.ndarray | None]:
    """Per-row presence score in 0–1, the method, and optional full class probabilities.

    The segmenter path is preferred: max P(curve) in the row. A reference LAS is never consulted.
    """
    ink = ink_mask(panel)
    probs = None
    if curve_prob is None and use_segmenter:
        probs = _segment_panel(ink)
        if probs is not None:
            # curve class (index 2 on the bundled 4-class model)
            curve_prob = probs[2] if probs.shape[0] >= 3 else sum(
                probs[i] for i in range(probs.shape[0]))  # fallback: shouldn't happen
    if curve_prob is not None:
        cp = np.asarray(curve_prob, float)
        if cp.ndim == 1:
            score = cp.astype(np.float32)
        else:
            if cp.shape[:2] != ink.shape and cp.shape[-2:] != ink.shape:
                raise ValueError(f"curve_prob shape {cp.shape} does not match panel {ink.shape}")
            if cp.shape[:2] == ink.shape:
                score = cp.max(axis=1).astype(np.float32) if cp.ndim == 2 else cp.max(axis=-1).astype(np.float32)
            else:
                score = cp.max(axis=-1).astype(np.float32)
        return score, "segmenter_pmax", probs
    return non_grid_stroke(ink), "nongrid_stroke", None


def detect_present_intervals(panel: np.ndarray, px_per_ft: float | None = None,
                             curve_prob: np.ndarray | None = None, use_segmenter: bool = True,
                             smooth_ft: float = SMOOTH_FT, min_gap_ft: float = MIN_GAP_FT,
                             min_present_ft: float = MIN_PRESENT_FT,
                             p_max: float = P_MAX_THRESH, stroke_thresh: float = STROKE_THRESH
                             ) -> list[tuple[int, int]]:
    """Panel-relative inclusive ``(row0, row1)`` intervals where a curve appears to exist."""
    return presence_details(panel, px_per_ft=px_per_ft, curve_prob=curve_prob,
                            use_segmenter=use_segmenter, smooth_ft=smooth_ft,
                            min_gap_ft=min_gap_ft, min_present_ft=min_present_ft,
                            p_max=p_max, stroke_thresh=stroke_thresh)["intervals"]


def presence_details(panel: np.ndarray, px_per_ft: float | None = None,
                     curve_prob: np.ndarray | None = None, use_segmenter: bool = True,
                     smooth_ft: float = SMOOTH_FT, min_gap_ft: float = MIN_GAP_FT,
                     min_present_ft: float = MIN_PRESENT_FT,
                     p_max: float = P_MAX_THRESH, stroke_thresh: float = STROKE_THRESH) -> dict:
    """Intervals plus the score, method, print-block gaps, and the fraction of rows marked as a gap."""
    ppf = _px_per_ft(px_per_ft)
    score, method, probs = present_score(panel, curve_prob=curve_prob, use_segmenter=use_segmenter)
    sm = _smooth(score, int(round(smooth_ft * ppf)))
    thr = float(p_max if method == "segmenter_pmax" else stroke_thresh)
    ivs = close_and_drop(sm >= thr, int(round(min_gap_ft * ppf)), int(round(min_present_ft * ppf)))
    # If the caller passed a 2-D P(curve) only, we still run print-block cues from ink;
    # text-class is used when full segmenter probabilities are available.
    if probs is None and curve_prob is not None:
        probs = np.asarray(curve_prob)
    print_ivs = print_block_intervals(panel, class_probs=probs, px_per_ft=ppf)
    ivs = subtract_intervals(ivs, print_ivs, min_keep=int(round(min_present_ft * ppf)))
    n = len(score)
    present_px = int(sum(b - a + 1 for a, b in ivs))
    return dict(intervals=ivs, score=sm, raw_score=score, method=method, threshold=thr,
                px_per_ft=ppf, n_rows=n, present_rows=present_px,
                present_frac=present_px / n if n else 0.0,
                gap_frac=(n - present_px) / n if n else 0.0,
                print_blocks=print_ivs)


def _slice_kw(kw: dict, a: int, b: int, H: int) -> dict:
    """Slice panel-shaped arrays in ``kw`` to the interval ``[a, b]`` (inclusive)."""
    out = dict(kw)
    for k, v in list(out.items()):
        if isinstance(v, np.ndarray) and v.ndim >= 2 and v.shape[0] == H:
            out[k] = v[a:b + 1]
    return out


def _slim_details(d: dict) -> dict:
    return {k: d[k] for k in ("intervals", "method", "threshold", "px_per_ft", "n_rows",
                              "present_rows", "present_frac", "gap_frac", "print_blocks")}


def _filter_anchors(anchors, a_sheet: float, b_sheet: float):
    if not anchors:
        return None
    kept = [t for t in anchors if a_sheet <= t[0] <= b_sheet]
    return kept or None


def _empty_trace(panel: np.ndarray, row0: float, fy: int = 1, fx: int = 1) -> dict:
    """A full-panel trace of all-null values (no interval to follow)."""
    H = np.asarray(panel).shape[0]
    n = max(1, int(H // max(int(fy), 1)))
    fy = max(int(fy), 1)
    rows = float(row0) + np.arange(n) * fy + fy / 2.0
    nan = np.full(n, np.nan)
    z = np.zeros(n, bool)
    return dict(rows=rows, x=nan, null=np.ones(n, bool), wrapped=z, off_left=z, off_right=z,
                conf=np.zeros(n, float), x_unwrapped=nan, row0=float(row0), fy=fy, fx=int(fx),
                pad=0, _presence_stitched=True, present_intervals=[])


def _stitch_traces(panel: np.ndarray, row0: float, pieces: list[tuple[int, int, dict]],
                   stitch_candidates: bool = True) -> dict:
    """Join per-interval traces onto one full-panel row grid; gaps are null / NaN."""
    if not pieces:
        return _empty_trace(panel, row0)
    T0 = pieces[0][2]
    fy = int(T0.get("fy") or 1)
    H = panel.shape[0]
    # Same sampling as curve_tracing.finish_trace / hatch_rows: n = H // fy,
    # rows = row0 + arange(n)*fy + fy/2. Ceil would be one sample longer and break hatch.
    n = max(1, int(H // fy))
    rows = float(row0) + np.arange(n) * fy + fy / 2.0
    x = np.full(n, np.nan)
    null = np.ones(n, bool)
    wrapped = np.zeros(n, bool)
    off_l = np.zeros(n, bool)
    off_r = np.zeros(n, bool)
    conf = np.zeros(n, float)
    xu = np.full(n, np.nan)

    def slot(r):
        return int(np.clip(round((float(r) - row0) / fy - 0.5), 0, n - 1))

    for _, _, T in pieces:
        for i, r in enumerate(np.asarray(T["rows"], float)):
            k = slot(r)
            x[k] = T["x"][i]
            if T.get("null") is None:
                null[k] = False
            else:
                null[k] = bool(np.asarray(T["null"])[i])
            if T.get("wrapped") is not None:
                wrapped[k] = bool(np.asarray(T["wrapped"])[i])
            off_l[k] = bool(np.asarray(T["off_left"])[i])
            off_r[k] = bool(np.asarray(T["off_right"])[i])
            if T.get("conf") is not None:
                conf[k] = float(np.asarray(T["conf"])[i])
            if T.get("x_unwrapped") is not None:
                xu[k] = T["x_unwrapped"][i]
            else:
                xu[k] = T["x"][i]
    T = {k: v for k, v in T0.items() if k not in {
        "rows", "x", "null", "wrapped", "off_left", "off_right", "conf", "x_unwrapped",
        "path", "path_padded", "cost", "cost0", "labels", "candidates", "traced_panel",
        "prob_map", "_hatch_rows", "_hatch_rows_key"}}
    had_wrapped = any(T.get("wrapped") is not None for *_, T in pieces)
    T.update(rows=rows, x=x, null=null, wrapped=wrapped if had_wrapped else None,
             off_left=off_l, off_right=off_r,
             conf=conf, x_unwrapped=xu, row0=float(row0), fy=fy, fx=int(T0.get("fx") or 1),
             pad=int(T0.get("pad") or 0), _presence_stitched=True,
             present_intervals=[(int(row0) + a, int(row0) + b) for a, b, _ in pieces])
    def _copy(key, fill):
        if not all(T.get(key) is not None for *_, T in pieces):
            return None
        arrs = [np.asarray(T[key]) for *_, T in pieces]
        if arrs[0].ndim == 1:
            out = np.full(n, fill, dtype=arrs[0].dtype)
            for *_, T in pieces:
                a = np.asarray(T[key])
                for i, r in enumerate(np.asarray(T["rows"], float)):
                    if i < len(a):
                        out[slot(r)] = a[i]
            return out
        W_ = arrs[0].shape[-1]
        if any(a.ndim != 2 or a.shape[1] != W_ for a in arrs):
            return None
        out = np.full((n, W_), fill, dtype=arrs[0].dtype)
        for *_, T in pieces:
            a = np.asarray(T[key])
            for i, r in enumerate(np.asarray(T["rows"], float)):
                if i < len(a):
                    out[slot(r)] = a[i]
        return out
    cost = _copy("cost", np.float32(0.8))
    if cost is not None:
        T["cost"] = cost
        T["cost0"] = cost.copy()
    for key, fill in (("path", 0), ("path_padded", 0), ("cost_conv", np.float32(0.8))):
        arr = _copy(key, fill)
        if arr is not None:
            T[key] = arr
    labels = _copy("labels", 0)
    if labels is not None:
        T["labels"] = labels
    if T0.get("params"):
        T["params"] = dict(T0["params"])
    tp0 = T0.get("traced_panel")
    if tp0 is not None and np.asarray(tp0).shape[0] == H:
        T["traced_panel"] = tp0
    elif all(P.get("traced_panel") is not None for *_, P in pieces):
        # each interval's grid-free panel at its own rows (no ink outside the traced intervals)
        tp = np.zeros(np.asarray(panel).shape[:2], bool)
        for *_, P in pieces:
            a = int(round(float(P.get("row0", row0)) - float(row0)))
            sub = np.asarray(P["traced_panel"], bool)
            b = min(H, a + sub.shape[0])
            if 0 <= a < b and sub.shape[1] == tp.shape[1]:
                tp[a:b] = sub[:b - a]
        T["traced_panel"] = tp
    else:
        T["traced_panel"] = np.asarray(panel)
    on = (_copy("on_ink", False) if all(np.ndim(P.get("on_ink")) == 1 for *_, P in pieces) else None)
    if on is not None:
        T["on_ink"] = on
    else:
        T.pop("on_ink", None)
    br = (_copy("bridged", False) if all(np.ndim(P.get("bridged")) == 1 for *_, P in pieces) else None)
    if br is not None:
        T["bridged"] = br
    else:
        T.pop("bridged", None)
    if all(P.get("ruled_rows") is not None for *_, P in pieces):
        rr = np.zeros(H, bool)
        for *_, P in pieces:
            a = int(round(float(P.get("row0", row0)) - float(row0)))
            sub = np.asarray(P["ruled_rows"], bool)
            b = min(H, a + len(sub))
            if 0 <= a < b:
                rr[a:b] = sub[:b - a]
        T["ruled_rows"] = rr
    else:
        T.pop("ruled_rows", None)
    # the drawn ink path of every interval, moved onto the full-panel rows
    ip = []
    for *_, P in pieces:
        dr = float(P.get("row0", row0)) - float(row0)
        for pc in (P.get("ink_path") or []):
            ip.append(dict(pc, r=np.asarray(pc["r"], float) + dr, t=np.asarray(pc["t"], float) + dr))
    T["ink_path"] = ip
    # Keep multi-curve candidates: stitch each candidate on the same full-panel grid.
    if stitch_candidates and all(isinstance(P.get("candidates"), (list, tuple)) and P["candidates"] for *_, P in pieces):
        n_c = len(pieces[0][2]["candidates"])
        if n_c and all(len(P["candidates"]) == n_c for *_, P in pieces):
            T["candidates"] = [
                _stitch_traces(panel, row0, [(a, b, P["candidates"][i]) for a, b, P in pieces],
                               stitch_candidates=False)
                for i in range(n_c)
            ]
            T["picked"] = pieces[0][2].get("picked", 0)
    return T


def trace_skipping_gaps(trace_fn, panel: np.ndarray, row0: float = 0,
                        px_per_ft: float | None = None, curve_prob=None,
                        use_segmenter: bool = True, intervals=None, **kw) -> dict:
    """Trace each present interval independently, start to end, and leave every gap as NaN.

    Never traces the whole panel as one continuous line. ``intervals`` is an optional
    list of panel-relative ``(row0, row1)`` bands (a user's edits); when omitted, the
    intervals are detected from the scan (including printed text / header / legend
    blocks as gaps). ``trace_fn`` is ``curve_tracing.trace_track`` or a small wrapper
    around ``trace_multi``.
    """
    H = np.asarray(panel).shape[0]
    if intervals is None:
        details = presence_details(panel, px_per_ft=px_per_ft, curve_prob=curve_prob,
                                   use_segmenter=use_segmenter)
        ivs = details["intervals"]
    else:
        ivs = [(int(max(0, a)), int(min(H - 1, b))) for a, b in intervals if b >= a]
        details = dict(intervals=ivs, method="user", threshold=None, px_per_ft=_px_per_ft(px_per_ft),
                       n_rows=H, present_rows=int(sum(b - a + 1 for a, b in ivs)),
                       present_frac=0.0, gap_frac=0.0, print_blocks=[])
        details["present_frac"] = details["present_rows"] / H if H else 0.0
        details["gap_frac"] = 1.0 - details["present_frac"]
    anchors = kw.get("anchors_px")
    if not ivs:
        T = _empty_trace(panel, row0)
        T["presence"] = _slim_details(details)
        return T
    # Each interval is traced on its own, even if there is only one and it covers
    # almost the whole panel: leading/trailing gaps and print blocks stay untraced.
    # Sub-panel starts must fall on the same fy sampling grid as the full panel
    # (rows = row0 + k*fy + fy/2), otherwise stitch leaves holes and every other
    # sample stays null.
    fy = int(np.clip(round(px_per_ft * 0.2), 1, 4)) if px_per_ft else 3
    pieces = []
    for a, b in ivs:
        a_al = int(np.ceil(a / fy) * fy)
        b_al = int(np.floor((b + 1) / fy) * fy) - 1
        a_al = max(0, a_al); b_al = min(H - 1, b_al)
        if (b_al - a_al + 1) < 16:
            continue
        sub_kw = _slice_kw(kw, a_al, b_al, H)
        sub_kw["anchors_px"] = _filter_anchors(anchors, row0 + a_al, row0 + b_al)
        try:
            T = trace_fn(np.asarray(panel)[a_al:b_al + 1], row0 + a_al, px_per_ft=px_per_ft, **sub_kw)
        except Exception:
            if (b_al - a_al + 1) < 64:
                continue
            raise
        pieces.append((a_al, b_al, T))
    if not pieces:
        T = _empty_trace(panel, row0)
        T["presence"] = _slim_details(details)
        return T
    out = _stitch_traces(panel, row0, pieces)
    out["presence"] = _slim_details(details)
    return out
