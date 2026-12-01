# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""separation: per-pixel grid / curve / other labels for a (straightened) track panel, by rules.

- grid: long thin straight runs (vertical or horizontal) no wider than the grid-line width;
- other: text (rows of small blobs side by side: depth numbers, remarks, handwriting) and stamps /
  blocks (large components that are densely filled), i.e. ink that is neither grid nor curve;
- curve: the remaining ink.
``other`` is what the tracer must ignore; ``grid`` is crossed but not followed (curve_tracing
already treats straight lines as neutral). A trained segmentation model can replace these rules
where it is confident (see ml_seg)."""
from __future__ import annotations
import numpy as np

PAPER, GRID, CURVE, OTHER = 0, 1, 2, 3


def grid_mask(ink: np.ndarray, length: int = 61, max_width: int = 3) -> np.ndarray:
    """Long straight thin lines (grid). Thick straight runs (a flat curve) are not grid."""
    import cv2
    from pylogdigitizer.grid_rectify import line_response
    ink = np.asarray(ink, bool)
    g = line_response(ink, "v", length) | line_response(ink, "h", length)
    # too wide to be a grid line: survives an opening wider than max_width across the line
    wv = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, max_width + 1), np.uint8)).astype(bool)
    wh = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((max_width + 1, 1), np.uint8)).astype(bool)
    vg = line_response(ink, "v", length) & ~wv
    hg = line_response(ink, "h", length) & ~wh
    out = (vg | hg) & g
    # full-width horizontal bands of any thickness (thick depth lines are > max_width) are grid,
    # except where a curve stroke crosses them (ink right above and below the band)
    bands = hline_bands(ink)
    for a, e in bands:
        up = ink[max(0, a - 3):a].any(axis=0) if a > 0 else np.zeros(ink.shape[1], bool)
        dn = ink[e:e + 3].any(axis=0)
        cross = cv2.dilate((up & dn).astype(np.uint8)[None], np.ones((1, 5), np.uint8))[0].astype(bool)
        out[a:e] |= ink[a:e] & ~cross[None, :]
    return out


def hline_bands(ink: np.ndarray, frac: float = 0.6, max_h: int = 40, min_run: float = 0.25) -> list[tuple[int, int]]:
    """Full-track-width horizontal line bands (thin grid rows and thick depth lines, e.g. every
    100 ft), as (first_row, end_row). A row belongs to a band when >= ``frac`` of it is ink in
    horizontal runs of >= ``min_run`` x width (a curve, even a flat one, never fills a row like that);
    bands taller than ``max_h`` rows (stamps, header blocks) are dropped."""
    ink = np.asarray(ink, bool)
    h, w = ink.shape
    if not h or not w:
        return []
    import cv2
    L = max(15, int(min_run * w))
    runs = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, L), np.uint8)).astype(bool)
    rows = np.flatnonzero(runs.mean(axis=1) >= frac)
    if not len(rows):
        return []
    out = []
    for b in np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1):
        a, e = int(b[0]), int(b[-1]) + 1
        # include the faded fringe rows of the band (half coverage) on both sides
        cov = runs.mean(axis=1)
        while a > 0 and cov[a - 1] >= frac / 2:
            a -= 1
        while e < h and cov[e] >= frac / 2:
            e += 1
        if e - a <= max_h and (not out or a > out[-1][1]):
            out.append((a, e))
    return out


def band_rows_mask(h: int, bands) -> np.ndarray:
    m = np.zeros(h, bool)
    for a, e in bands:
        m[a:e] = True
    return m


def thick_band_anchors(bands, min_h: int | None = None) -> list[float]:
    """Centre rows of the thicker bands (heavier than the median grid row: the 50/100-ft depth
    lines). Periodic in depth, so usable as depth anchors / QC of the label lattice."""
    if not bands:
        return []
    hs = np.array([e - a for a, e in bands])
    thr = min_h if min_h is not None else max(np.median(hs) * 1.6, np.median(hs) + 2)
    return [0.5 * (a + e - 1) for (a, e), hh in zip(bands, hs) if hh >= thr]


def other_mask(ink: np.ndarray, grid: np.ndarray | None = None, char_h: tuple[int, int] = (6, 45),
               min_chars: int = 3, gap: float = 1.2, stamp_min: int = 80, stamp_fill: float = 0.3) -> np.ndarray:
    """Text lines (>= ``min_chars`` character-sized blobs side by side on one baseline, gaps <=
    ``gap`` x height) and stamps (components >= ``stamp_min`` px both ways with fill >= ``stamp_fill``)."""
    import cv2
    ink = np.asarray(ink, bool)
    if grid is None:
        grid = grid_mask(ink)
    rest = (ink & ~grid).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(rest, connectivity=8)
    out = np.zeros(ink.shape, bool)
    x, y, w, h, a = st[:, 0], st[:, 1], st[:, 2], st[:, 3], st[:, 4]
    keep = np.zeros(n, bool)
    ch = np.flatnonzero((h >= char_h[0]) & (h <= char_h[1]) & (w <= 3 * h) & (w >= 2))
    ch = ch[ch > 0]
    if len(ch):
        o = ch[np.argsort(x[ch], kind="stable")]
        xo = x[o]
        hmax = int(h[o].max())
        used = set()
        for i in o:   # greedy chains to the right on the same baseline
            if i in used:
                continue
            chain = [i]
            while True:
                j0 = chain[-1]; best = None
                lo = np.searchsorted(xo, x[j0] + w[j0] - 2, "left")
                hi = np.searchsorted(xo, x[j0] + w[j0] + gap * max(h[j0], hmax), "right")
                for j in o[lo:hi]:
                    if j in used or j in chain:
                        continue
                    dx = x[j] - (x[j0] + w[j0])
                    if -2 <= dx <= gap * max(h[j0], h[j]) and abs((y[j] + h[j]) - (y[j0] + h[j0])) <= 0.35 * max(h[j0], h[j]) \
                            and 0.6 <= h[j] / h[j0] <= 1.6:
                        if best is None or dx < best[0]:
                            best = (dx, j)
                if best is None:
                    break
                chain.append(best[1])
            if len(chain) >= min_chars:
                keep[chain] = True; used.update(chain)
    out = keep[lab] & rest.astype(bool)
    # stamps / filled blocks: what survives a square opening far wider than any curve stroke
    k = max(9, stamp_min // 6)
    solid = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    if solid.any():
        m, sl, ss, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
        ok = np.zeros(m, bool)
        ok[1:] = (ss[1:, 2] >= stamp_min) & (ss[1:, 3] >= stamp_min) & (ss[1:, 4] >= stamp_fill * ss[1:, 2] * ss[1:, 3])
        out |= cv2.dilate(ok[sl].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ink
    return out


def classify(ink: np.ndarray, **kw) -> np.ndarray:
    """uint8 labels PAPER / GRID / CURVE / OTHER."""
    ink = np.asarray(ink, bool)
    g = grid_mask(ink, **{k: v for k, v in kw.items() if k in ("length", "max_width")})
    o = other_mask(ink, g)
    lab = np.zeros(ink.shape, np.uint8)
    lab[ink] = CURVE; lab[g] = GRID; lab[o] = OTHER
    return lab


def _runs(row: np.ndarray) -> list:
    """(start, end-exclusive-1) of True runs in a 1-D bool row."""
    d = np.diff(np.r_[0, row.astype(np.int8), 0])
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return [(int(p), int(q) - 1) for p, q in zip(st, en)]


def _bridge_along(rest: np.ndarray, cand: np.ndarray, reach: int, sigma: float = 6.0) -> np.ndarray:
    """Candidate pixels that have ``rest`` ink on BOTH sides along the local stroke direction
    (structure-tensor orientation of the blurred remaining ink) within ``reach`` px: a gap the
    curve itself runs through, not a cross-direction closing."""
    import cv2
    f = cv2.GaussianBlur(rest.astype(np.float32), (0, 0), 1.5)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sigma); jyy = cv2.GaussianBlur(gy * gy, (0, 0), sigma)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sigma)
    near = cv2.dilate(rest.astype(np.uint8), np.ones((2 * reach + 1, 2 * reach + 1), np.uint8)).astype(bool)
    ys, xs = np.nonzero(cand & near)
    out = np.zeros_like(rest)
    if not len(ys):
        return out
    th = 0.5 * np.arctan2(2 * jxy[ys, xs], jxx[ys, xs] - jyy[ys, xs])   # gradient orientation
    ty, tx = np.cos(th), -np.sin(th)          # stroke direction = perpendicular to gradient
    Hh, Ww = rest.shape
    hit = []
    for sgn in (1, -1):
        h = np.zeros(len(ys), bool)
        for k in range(1, reach + 1):
            yy = np.clip(np.rint(ys + sgn * k * ty).astype(int), 0, Hh - 1)
            xx = np.clip(np.rint(xs + sgn * k * tx).astype(int), 0, Ww - 1)
            h |= rest[yy, xx]
        hit.append(h)
    ok = hit[0] & hit[1]
    out[ys[ok], xs[ok]] = True
    return out


_RG_CACHE: dict = {}


def _ink_key(ink: np.ndarray, *extra) -> tuple:
    import hashlib
    a = np.ascontiguousarray(np.asarray(ink, bool))
    return (a.shape, hashlib.blake2b(np.packbits(a).tobytes(), digest_size=16).hexdigest()) + extra


def remove_grid_cached(ink: np.ndarray, **kw) -> np.ndarray:
    """:func:`remove_grid` memoised on the ink content (+ kwargs); identical output. Small LRU (4)."""
    key = _ink_key(ink, tuple(sorted(kw.items())))
    hit = _RG_CACHE.pop(key, None)
    if hit is None:
        hit = remove_grid(ink, **kw)
        hit.setflags(write=False)
    _RG_CACHE[key] = hit
    while len(_RG_CACHE) > 4:
        _RG_CACHE.pop(next(iter(_RG_CACHE)))
    return hit.copy()


def remove_grid(ink: np.ndarray, length: int = 61, max_width: int = 3, ref_length: int = 301,
                max_bridge: int = 41, return_masks: bool = False, col_frac: float = 0.3,
                use_seg: bool = False, short_length: int = 21, curve_thr: float = 0.5, prob=None):
    """Grid-removed ink: what is left for the tracer once the grid lattice is erased.

    Erased: thin vertical / horizontal grid lines (:func:`grid_mask` rules), full-width horizontal
    bands of any thickness (heavy depth lines, :func:`hline_bands`) and long straight vertical runs
    of any width (thick reference / bit-size lines, >= ``ref_length`` px). Only pixels whose local
    stroke runs along the line direction are erased: a curve crossing a line keeps its pixels
    there, because the gap left in it is bridged by a closing ACROSS the line (vertical closing
    for horizontal lines, horizontal closing for vertical lines) whose result is put back only on
    erased pixels. Gaps up to ``max_bridge`` px (thickest band + 1) are bridged.
    ``return_masks``: also return (h_mask, v_mask, restored)."""
    import cv2
    from pylogdigitizer.grid_rectify import line_response
    ink = np.asarray(ink, bool)
    u8 = ink.astype(np.uint8)
    wv = cv2.morphologyEx(u8, cv2.MORPH_OPEN, np.ones((1, max_width + 1), np.uint8)).astype(bool)
    wh = cv2.morphologyEx(u8, cv2.MORPH_OPEN, np.ones((max_width + 1, 1), np.uint8)).astype(bool)
    H = line_response(ink, "h", length) & ~wh
    V = line_response(ink, "v", length) & ~wv
    bands = hline_bands(ink)
    hb = 1
    for a, e in bands:
        H[a:e] |= ink[a:e]
        hb = max(hb, e - a)
    if ref_length and ink.shape[0] >= ref_length:
        V |= line_response(wv, "v", ref_length, tilt=0) & ink   # thick straight vertical runs only
    # detected grid columns (column ink fraction, robust to dashed / broken lines): erase every
    # pixel inside the column whose horizontal ink run is no wider than the column (a curve
    # crossing it is wider and is kept; narrow steep crossings are restored by closing below)
    from pylogdigitizer.track_grid_detection import vertical_lines
    cols = []
    for l in vertical_lines(ink, col_frac):
        x0, x1 = max(0, l["x0"] - 1), min(ink.shape[1], l["x1"] + 1)
        cols.append((x0, x1, l["width"]))
    if cols:
        d = np.diff(np.pad(ink.astype(np.int8), ((0, 0), (1, 1))), axis=1)
        runlen = np.zeros(ink.shape, np.int32)
        for yy, xs in enumerate(d):
            st, en = np.flatnonzero(xs == 1), np.flatnonzero(xs == -1)
            for p_, q_ in zip(st, en):
                runlen[yy, p_:q_] = q_ - p_
        for x0, x1, w in cols:
            V[:, x0:x1] |= ink[:, x0:x1] & (runlen[:, x0:x1] <= w + 1)
    if use_seg or prob is not None:
        # v3: short partial-width horizontal dashes too, then let the seg model protect curve
        # pixels (on / along grid columns, beside thick reference lines) from the line masks
        H |= line_response(ink, "h", short_length, tilt=1) & ~wh
        if prob is None:
            from pylogdigitizer import segmentation as sgm
            prob = sgm.predict_cached(ink)
            pc, pg = prob[sgm.CURVE], prob[sgm.GRID]
        else:
            pc, pg = prob
        protect = ink & (pc >= curve_thr) & (pc > pg)
        H &= ~protect
        V &= ~protect
        # thick partial-width horizontal lines (heavy depth lines broken by the track edges,
        # missed by hline_bands): straight runs >= 30% of the width, any thickness <= max_bridge.
        # Geometry wins over the seg model here; crossings are bridged below.
        L = max(length, int(0.3 * ink.shape[1]))
        th = line_response(wh, "h", L, tilt=0) & ink & ~protect
        if th.any():
            tall = cv2.morphologyEx(th.astype(np.uint8), cv2.MORPH_OPEN, np.ones((max_bridge, 1), np.uint8)).astype(bool)
            H |= th & ~tall
        rest = ink & ~H & ~V
        cand = (H | V) & ink
        restored = np.zeros_like(rest)
        for _ in range(3):          # grow the bridge from both stroke ends inward
            add = _bridge_along(rest | restored, cand & ~restored, max_bridge // 2)
            if not add.any():
                break
            restored |= add
        out = rest | restored
        if return_masks:
            return out, H, V, restored
        return out
    vw = 1
    if V.any():
        n, lab, st, _ = cv2.connectedComponentsWithStats(V.astype(np.uint8), connectivity=8)
        if n > 1:
            vw = int(min(max_bridge - 1, np.percentile(st[1:, 2], 90)))
    rest = ink & ~H & ~V
    kh = min(max_bridge, hb + 2) | 1
    kv = min(max_bridge, vw + 2) | 1
    close_v = cv2.morphologyEx(rest.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((kh, 1), np.uint8)).astype(bool)
    close_h = cv2.morphologyEx(rest.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((1, kv), np.uint8)).astype(bool)
    restored = (H & close_v) | (V & close_h)
    # oblique crossings of erased horizontal strips: join stroke runs just above and below the
    # strip along the curve direction (straight segment, mean run width)
    rest2 = rest | restored
    hrow = H.mean(1) > 0.3
    y = 0
    n_rows, W = ink.shape
    while y < n_rows:
        if not hrow[y]:
            y += 1
            continue
        a = y
        while y < n_rows and hrow[y]:
            y += 1
        e = y
        if a == 0 or e >= n_rows or e - a > max_bridge:
            continue
        up, dn = _runs(rest2[a - 1]), _runs(rest2[e])
        if not up or not dn:
            continue
        h = e - a + 1
        dcen = np.array([(p + q) / 2 for p, q in dn])
        for p, q in up:
            c = (p + q) / 2
            j = int(np.argmin(np.abs(dcen - c)))
            if abs(dcen[j] - c) > 2 * h + 6:
                continue
            p2, q2 = dn[j]
            w = max(q - p, q2 - p2) / 2
            for k, yy in enumerate(range(a, e)):
                t = (k + 1) / h
                cc = c + t * (dcen[j] - c)
                x0, x1 = int(max(0, np.floor(cc - w))), int(min(W, np.ceil(cc + w) + 1))
                restored[yy, x0:x1] |= ink[yy, x0:x1]
    # a crossing pixel of both families (curve through a grid node) also counts once both closings agree
    out = rest | restored
    if return_masks:
        return out, H, V, restored
    return out


def _line_bands(frac: np.ndarray, thr: float, grow: int = 3, max_w: int = 40, trim: bool = True) -> list[tuple[int, int]]:
    """(start, end) of the runs where a column / row ink share is >= ``thr`` (grid lines of a
    straightened panel), widened by at most ``grow`` px over the faded line edges."""
    out = []
    for a, b in _runs(frac >= thr):
        b += 1; a0, b0 = a, b
        while a > 0 and a0 - a < grow and frac[a - 1] >= thr / 3:
            a -= 1
        while b < len(frac) and b - b0 < grow and frac[b] >= thr / 3:
            b += 1
        if b - a <= max_w:
            out.append((a, b))
    if len(out) >= 4:
        # grid lines repeat at one spacing; a band with no neighbour one or two spacings away is a
        # curve stroke that happened to fill the row / column (a gamma-ray kick), not a grid line
        c = np.array([(a + b) / 2 for a, b in out]); sp = float(np.median(np.diff(c)))
        dd = np.abs(c[:, None] - c[None, :]) / max(sp, 1.0)
        ok = (((dd > 0.85) & (dd < 1.15)) | ((dd > 1.85) & (dd < 2.15))).any(axis=1)
        out = [o for o, k in zip(out, ok) if k]
        # a band right beside a line whose ink share stays well below the lines' own (a heavy curve
        # swing next to a depth line): curve, not grid; erasing it would cut the curve out there
        pk = np.array([frac[a:b].max() for a, b in out])
        if len(pk) >= 4:
            out = [o for o, m in zip(out, pk) if m >= 0.6 * float(np.median(pk))]
        # a stroke lying along a grid line widens its band: keep only the line's own rows there
        # (``trim=False`` for depth lines: each is measured on its own later, so a thick 50 / 100 ft
        # line keeps its full width)
        hgt = np.array([b - a for a, b in out]); hm = float(np.median(hgt)) if len(hgt) else 0
        trimmed = []
        for a, b in out:
            if trim and b - a > 1.5 * hm + 2:
                core = np.flatnonzero(frac[a:b] >= 0.8 * frac[a:b].max())
                a, b = a + int(core[0]), a + int(core[-1]) + 1
            trimmed.append((a, b))
        out = trimmed
    return out



def _depth_line_core(ink: np.ndarray, a: int, b: int, skip: np.ndarray) -> np.ndarray:
    """Pixels of the depth line itself in the row band ``[a, b)`` (shape ``(b - a, w)``).

    A curve that runs along or across a depth line merges with it into one thick black band.
    The line's own rows are measured in its clean columns (where the run of ink through the
    band's darkest row is no longer than usual); only ink in those rows that is joined, down
    its column, to the darkest row is the line. Curve ink above or below those rows, or cut
    off from the line by paper, stays. ``skip``: columns to leave out (vertical grid lines)."""
    band = ink[a:b]
    h, w = band.shape
    use = ~skip
    if h < 3 or use.sum() < 10:
        return band.copy()
    frac = band[:, use].mean(axis=1)
    rc = int(np.flatnonzero(frac >= frac.max() - 1e-9).mean().round())
    p = np.full(w, -1); q = np.full(w, -1)
    for c in np.flatnonzero(use & band[rc]):
        col = band[:, c]
        u = rc
        while u > 0 and col[u - 1]:
            u -= 1
        v = rc + 1
        while v < h and col[v]:
            v += 1
        p[c], q[c] = u, v
    has = p >= 0
    if has.sum() < 10:
        return band.copy()
    ln = q - p
    # the line's own thickness: its usual (median) run, unless a steady stretch of it (median over
    # 9 neighbouring columns) is clearly thinner: then a curve runs along the line over much of it
    # and that bare stretch is the line
    lh = ln[has]
    t = float(np.median(lh))
    k = min(9, len(lh))
    thin = min(np.median(lh[i:i + k]) for i in range(len(lh) - k + 1))
    if thin <= t - 3:
        t = thin
    clean = has & (ln <= t + 1)
    if clean.sum() < 3:
        return band.copy()
    cols = np.arange(w)
    # the line's own rows in every column, from the clean columns nearby (it may wander a px or two)
    l0 = np.floor(np.interp(cols, cols[clean], p[clean])).astype(int) - 1
    l1 = np.ceil(np.interp(cols, cols[clean], q[clean])).astype(int) + 1
    core = np.zeros_like(band)
    for c in np.flatnonzero(use):
        if clean[c]:
            core[p[c]:q[c], c] = True                       # only the line here
        elif has[c]:
            core[max(p[c], l0[c]):min(q[c], l1[c]), c] = True   # line + curve: the line's rows
        else:
            core[max(0, l0[c]):max(0, l1[c]), c] = band[max(0, l0[c]):max(0, l1[c]), c]  # line broken here
    # ink left in the band that does not reach past it (above or below) is line residue
    import cv2
    lo, hi = max(0, a - 1), min(len(ink), b + 1)
    rest = ink[lo:hi] & ~skip[None, :]; rest[a - lo:a - lo + h] &= ~core   # grid columns out
    n, lab = cv2.connectedComponents(rest.astype(np.uint8), connectivity=8)
    out_rows = np.zeros(hi - lo, bool); out_rows[:a - lo] = True; out_rows[a - lo + h:] = True
    reach = np.zeros(n, bool); reach[np.unique(lab[out_rows])] = True
    left = lab[a - lo:a - lo + h]
    core |= band & ~reach[left]
    return core


def _drop_edge_slivers(out: np.ndarray, edge: np.ndarray, max_w: int = 4, zone: int = 16,
                       line_share: float = 0.1, tol: int = 3, long_v: int = 41, gap: int = 4) -> np.ndarray:
    """Leftover track-edge line ink (``edge``: the erased edge-line columns).

    Erased: (1) thin pieces right beside the edge line, every row of them at most ``max_w`` px
    wide and not joined to wider ink (a curve hugging the edge is wider somewhere, or joins one);
    (2) from ``gap`` to ``2 * zone`` px off the edge, the pixels of an exactly vertical run at least
    ``long_v`` rows long (an edge grid line a bit off the edge; a curve does not stay in one column
    that long), except rows where it touches other ink (a curve crossing or joining it);
    (3) within ``zone`` px of the edge, a faint or broken vertical line (columns inked over
    ``line_share`` of the panel and at least twice the zone's usual share: the real edge line
    where a heavy border beside it was taken for the edge): runs within ``tol`` px of those
    columns. A curve crossing them reaches further and stays."""
    import cv2
    h, w = out.shape
    if not edge.any() or h == 0:
        return out
    out = out.copy()
    share = out.mean(axis=0)
    for a, b in _runs(edge):
        b += 1
        if a == 0 and b < w:
            z0, z1, side = b, min(w, b + zone), "L"
        elif b >= w and a > 0:
            z0, z1, side = max(0, a - zone), a, "R"
        else:
            continue
        # (1) thin pieces beside the edge line
        thin = np.zeros_like(out)
        for y in np.flatnonzero(out[:, z0] if side == "L" else out[:, z1 - 1]):
            for p, q in _runs(out[y]):
                if (p <= z0 <= q if side == "L" else p <= z1 - 1 <= q) and q - p + 1 <= max_w:
                    thin[y, p:q + 1] = True
        if thin.any():
            wide = cv2.dilate((out & ~thin).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            n, lab = cv2.connectedComponents(thin.astype(np.uint8), connectivity=8)
            joined = np.zeros(n, bool); joined[np.unique(lab[thin & wide])] = True
            out &= ~(thin & ~joined[lab])
        # (2) a long straight vertical line along the edge (a bit off it): only its own pixels go
        # (not right at the edge: a curve hugging it, as a wrapped strand, is left to rule (1))
        zw0, zw1 = (z0 + gap, min(w, z0 + 2 * zone)) if side == "L" else (max(0, z1 - 2 * zone), z1 - gap)
        sub = out[:, zw0:zw1].astype(np.uint8)
        if h >= long_v:
            vl = cv2.morphologyEx(sub, cv2.MORPH_OPEN, np.ones((long_v, 1), np.uint8)).astype(bool)
            if vl.any():
                # rows where the line touches other ink (a curve crossing or joining it) stay
                other = cv2.dilate((sub.astype(bool) & ~vl).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
                vl[(vl & other).any(axis=1)] = False
                out[:, zw0:zw1] &= ~vl
        # (3) a faint straight line near the edge
        zs = share[z0:z1]
        lined = np.zeros(w, bool); lined[z0:z1] = (zs >= line_share) & (zs >= 2 * np.median(zs))
        lc = np.flatnonzero(lined)
        if not len(lc):
            continue
        for y in np.flatnonzero(out[:, lc[0]:lc[-1] + 1].any(axis=1)):
            for p, q in _runs(out[y]):
                if p >= lc[0] - tol and q <= lc[-1] + tol and lined[p:q + 1].any():
                    out[y, p:q + 1] = False
    return out

def _regular_lattice(bands: list[tuple[int, int]], min_n: int = 6) -> bool:
    """True when ``bands`` look like a grid: many lines at one spacing (or twice that)."""
    if len(bands) < min_n:
        return False
    c = np.array([(a + b) / 2 for a, b in bands], float)
    sp = float(np.median(np.diff(c)))
    if sp < 8:
        return False
    rel = np.diff(c) / sp
    return float((((rel > 0.8) & (rel < 1.2)) | ((rel > 1.8) & (rel < 2.2))).mean()) >= 0.7


def _run_lengths(ink: np.ndarray) -> np.ndarray:
    """Length of the horizontal ink run each pixel belongs to (0 on paper)."""
    h, w = ink.shape
    d = np.diff(np.pad(ink.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    out = np.zeros((h, w), np.int32)
    ys, st = np.nonzero(d == 1); _, en = np.nonzero(d == -1)      # same order: row-major
    for y, p, q in zip(ys, st, en):
        out[y, p:q] = q - p
    return out


def remove_straight_grid(ink: np.ndarray, col_frac: float = 0.5, row_frac: float = 0.35,
                         max_col_w: int = 12, length: int = 61, ref_length: int = 301, max_bridge: int = 41, min_speck: int = 15, return_masks: bool = False,
                         along_lines: bool = False):
    """Grid removal for a STRAIGHTENED black-and-white track panel, where grid and curve are the
    same ink and the same width, but every grid line is now exactly vertical or horizontal.

    Grid lines are the columns / rows whose ink share is high (``col_frac`` / ``row_frac``: a curve
    never fills a whole column or row). Columns are taken over the whole panel first; if leftover
    vertical bands in a short window form a regular lattice, that window is measured again, so a
    grid that shears slowly down the hole is still found, but a near-vertical curve is not. Their
    pixels are erased, except where
    the ink run across the line reaches past it (a curve crossing it, straight or diagonally): there
    the pixels stay.
    Remaining gaps at crossings are bridged along the local stroke direction, and the specks left
    at grid nodes are dropped. A curve running ON a grid line is erased there too; the tracer then
    joins the gap straight, which gives the same value.
    A depth line that merges with a curve into a thick black band is erased only over its own
    rows (measured in its clean columns, :func:`_depth_line_core`); the curve ink beside it stays.
    Thin slivers left hugging a track-edge line are erased (:func:`_drop_edge_slivers`).
    ``return_masks``: also return the grid mask (lines found; depth lines over their whole band)
    and the kept crossing pixels.
    ``along_lines``: also keep curve ink running along a depth line (:func:`_along_depth_lines`);
    off by default: with two curves in a track it can join them at the depth lines."""
    import cv2
    ink = np.asarray(ink, bool)
    h, w = ink.shape
    rows = _line_bands(ink.mean(axis=1), row_frac, trim=False)
    off = np.ones(h, bool)                     # column share measured between the grid rows
    for a, b in rows:
        off[a:b] = False
    # Columns over the whole panel (the majority phase). A grid that shears slowly down the
    # hole leaves a regular lattice of leftover vertical lines in some windows; only then
    # are columns measured again in that window (a near-vertical curve can fill a column
    # in a short window and must not be taken for a grid line).
    frac_all = ink[off].mean(axis=0) if off.any() else ink.mean(axis=0)
    Gc, Gr = np.zeros_like(ink), np.zeros_like(ink)
    for a, b in _line_bands(frac_all, col_frac, max_w=max_col_w):
        Gc[:, a:b] = True
    win, step = min(401, h), max(1, min(401, h) // 2)
    y0 = 0
    while y0 < h:
        y1 = min(h, y0 + win)
        sl, offsl, gsl = ink[y0:y1], off[y0:y1], Gc[y0:y1]
        lfrac = (sl & ~gsl)[offsl].mean(axis=0) if offsl.any() else (sl & ~gsl).mean(axis=0)
        if _regular_lattice(_line_bands(lfrac, col_frac, max_w=max_col_w)):
            frac = sl[offsl].mean(axis=0) if offsl.any() else sl.mean(axis=0)
            for a, b in _line_bands(frac, col_frac, max_w=max_col_w):
                Gc[y0:y1, a:b] = True
        if y1 >= h:
            break
        y0 += step
    colskip = Gc.any(axis=0)
    for a, b in rows:          # only the line's own rows; curve ink merged with it stays
        Gr[a:b] = _depth_line_core(ink, a, b, colskip)
    G = Gc | Gr
    # short or faint grid lines the shares miss: exactly vertical / horizontal thin runs >= ``length``
    from pylogdigitizer.grid_rectify import line_response
    left = ink & ~G
    thin_v = ~cv2.morphologyEx(left.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, 4), np.uint8)).astype(bool)
    thin_h = ~cv2.morphologyEx(left.astype(np.uint8), cv2.MORPH_OPEN, np.ones((4, 1), np.uint8)).astype(bool)
    G |= (line_response(left, "v", length, tilt=0) & thin_v) | (line_response(left, "h", length, tilt=0) & thin_h)
    if h >= ref_length:        # heavy reference / border lines, any width, wandering a pixel or two
        G |= line_response(left, "v", ref_length, tilt=2)
    rest = ink & ~G
    # a crossing stroke: its ink run ACROSS the line reaches past the line (a pixel of the line itself
    # has a run no longer than the line is wide); steeper crossings are bridged below
    keep = np.zeros_like(ink)
    # track-edge lines (any width, as a heavy border): nothing lies beyond them
    solid = colskip | (frac_all >= col_frac)
    edge = np.zeros(w, bool)
    k = 0
    while k < w // 4 and solid[k]:
        k += 1
    edge[:k] = True
    k = 0
    while k < w // 4 and solid[w - 1 - k]:
        k += 1
    edge[w - k:] = True
    if Gc.any():
        rl = _run_lengths(ink & ~Gr)            # grid rows out: a node is not a crossing
        gw = _run_lengths(Gc)                    # local column width (may shift down the hole)
        keep |= Gc & (rl > gw + 1)
    if rows:
        # a stroke crossing a depth line: its ink run down the column is longer than the line there
        # and there is curve ink just above and just below it (within a few px: a curve running
        # along one side of the line is no crossing)
        nc = ink & ~Gc
        rl = _run_lengths(nc.T).T
        off = cv2.dilate((nc & ~Gr).astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        cols = np.arange(w)
        for a, b in rows:
            g = Gr[a:b]
            on = g.any(axis=0)
            top = np.clip(a + g.argmax(axis=0) - 5, 0, h - 1)
            bot = np.clip(b - g[::-1].argmax(axis=0) + 4, 0, h - 1)
            both = on & off[top, cols] & off[bot, cols]
            keep[a:b] |= g & both[None, :] & (rl[a:b] > g.sum(axis=0)[None, :] + 1)
    keep &= ink & G
    out = rest | keep
    # thin slivers hugging a track edge (the border line's ragged inner side): not curve
    out = _drop_edge_slivers(out, edge)
    # gaps left at crossings: join along the stroke direction; across a vertical line only a few px
    # (a longer reach would regrow the line itself from a crossing)
    for cand, reach in ((Gr, max_bridge // 2), (G & ~Gr, max_col_w // 2 + 1)):
        add = _bridge_along(out, ink & cand & ~out, reach)
        out |= add
    # specks, and pieces lying mostly on the grid lines (node blobs, line fragments): not curve
    n, lab, st, _ = cv2.connectedComponentsWithStats(out.astype(np.uint8), connectivity=8)
    off = np.bincount(lab[out & ~G], minlength=n)
    # (a piece with a good amount of ink off the lines is a curve touching them, e.g. a curve
    # wrapping at the track edge next to the border line, even if the bridges make it mostly line)
    drop = np.flatnonzero((st[:, cv2.CC_STAT_AREA] < min_speck)
                          | ((off < 0.4 * st[:, cv2.CC_STAT_AREA]) & (off < 8 * min_speck)))
    drop = drop[drop > 0]
    if len(drop):
        out &= ~np.isin(lab, drop)
    if along_lines:
        out |= _along_depth_lines(ink & ~Gc, out, rows, w)    # vertical grid lines stay out
    if return_masks:
        Gb = G.copy()               # depth lines reported over their whole band (rows a curve
        for a, b in rows:           # crossing them may be hidden in), though only the line's
            Gb[a:b] = True          # own rows were erased
        return out, Gb, keep
    return out


def remove_straight_grid_on_tracks(ink: np.ndarray, tracks, rows=None, **kwargs) -> np.ndarray:
    """Run :func:`remove_straight_grid` on each detected track panel and paste the result
    into a copy of the sheet. Areas outside the tracks are left as they are.

    This is the same call the tracer already makes on each panel
    (``curve_tracing.trace_track`` with ``grid_removed="straight"``). The app viewer
    uses it so the grid-removed layer shows what the tracer sees.

    ``tracks``: iterable of ``(x_left, x_right)`` sheet columns (the same bounds as
    :func:`curve_identify.track_ranges`).
    ``rows``: optional iterable of ``(r0, r1)`` sheet row ranges (depth sections).
    The tracer runs on one section at a time; when several sections are given,
    each track × section rectangle is cleaned separately. If omitted, each track
    is taken at full height. Extra ``kwargs`` go to :func:`remove_straight_grid`
    (the tracer uses the defaults, including ``along_lines=False``).
    """
    ink = np.asarray(ink, bool)
    out = ink.copy()
    H, W = ink.shape
    bands = list(rows) if rows else [(0, H)]
    for item in tracks:
        if isinstance(item, dict):
            c0, c1 = item["left"], item["right"]
        else:
            c0, c1 = item[0], item[1]
        c0, c1 = int(np.floor(float(c0))), int(np.ceil(float(c1)))
        c0, c1 = max(0, min(W, c0)), max(0, min(W, c1))
        if c1 - c0 < 20:
            continue
        for a, b in bands:
            a, b = int(np.floor(float(a))), int(np.ceil(float(b)))
            if a > b:
                a, b = b, a
            a, b = max(0, min(H, a)), max(0, min(H, b))
            if b - a < 50:
                continue
            # a long depth section is split into panels of about the height the tracer
            # uses, so row-share statistics are not washed out by a far part of the sheet
            for y0, y1 in _track_row_windows(a, b):
                out[y0:y1, c0:c1] = remove_straight_grid(ink[y0:y1, c0:c1], **kwargs)
    return out


def _track_row_windows(a: int, b: int, max_h: int = 2500, overlap: int = 200):
    """Vertical windows covering ``[a, b)``. Short panels are kept whole.

    The last window is a full ``max_h`` slice ending at ``b``, so a short
    tail does not overwrite a longer, cleaner result.
    """
    if b - a <= max_h:
        return [(a, b)]
    out, y, step = [], a, max(1, max_h - overlap)
    while y < b:
        if b - y <= max_h:
            out.append((max(a, b - max_h) if y > a else a, b))
            break
        out.append((y, y + max_h))
        y += step
    return out


def _along_depth_lines(ink: np.ndarray, out: np.ndarray, rows: list, w: int, extra: int = 2,
                       max_frac: float = 0.3) -> np.ndarray:
    """Curve ink running ALONG a depth line (erased with the line): in each depth-line band, ink
    thicker than the line itself (at least ``extra`` px over its usual thickness) that touches the
    curve ink kept above or below, as pieces narrower than ``max_frac`` of the track (a whole line
    that is thick everywhere is not curve)."""
    import cv2
    add = np.zeros_like(ink)
    for a, b in rows:
        band = ink[a:b] & ~out[a:b]
        if not band.any():
            continue
        col_ink = ink[a:b].sum(axis=0)
        t = int(np.median(col_ink[col_ink > 0])) if (col_ink > 0).any() else b - a
        thick = band & (col_ink >= t + extra)[None, :]
        if not thick.any():
            continue
        lo, hi = max(0, a - 1), min(len(ink), b + 1)
        n, lab, st, _ = cv2.connectedComponentsWithStats(thick.astype(np.uint8), connectivity=8)
        near = cv2.dilate(out[lo:hi].astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)[a - lo:a - lo + (b - a)]
        for i in range(1, n):
            piece = lab == i
            if st[i, cv2.CC_STAT_WIDTH] < max_frac * w and (piece & near).any():
                add[a:b] |= piece
    return add


def curve_layer(ink: np.ndarray, **kw) -> np.ndarray:
    """Ink with 'other' removed (grid kept: the tracer neutralises it and bridges across it)."""
    ink = np.asarray(ink, bool)
    return ink & ~other_mask(ink, grid_mask(ink))
