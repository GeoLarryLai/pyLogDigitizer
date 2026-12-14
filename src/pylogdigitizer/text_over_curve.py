# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""text_over_curve: printed or handwritten text that lies on a log curve.

The ink of such text is not the curve, so the first automatic trace does not follow it: inside every text box only the glyph
ink is left out (ink that is not continuous with the curve entering and leaving the box); the curve's own ink stays and is
traced. Where glyph and curve ink are merged, the few rows of contact are joined like a gap. Later retraces and manual
edits may still trace through that ink.

The boxes come from the OCR engine that is already used for depth labels (no extra dependency), read one band of
rows at a time and only beside the trace. A box is accepted only when it looks like text: high confidence, at
least two letters or digits, a wide and not too small or too large box, at least two separate ink parts, and the
trace runs through it. Anything else (a bend of the curve read as a letter, a stray mark) is left alone.
"""
from __future__ import annotations

import numpy as np

CONF_MIN = 0.90                 # recognition confidence (0-1)
CHARS_MIN = 2                   # letters or digits in the text
HEIGHT_PX = (10, 90)            # box height range, pixels of the track image (scans of about 200-400 dpi)
WIDTH_MIN = 24                  # box width, pixels
ASPECT_MIN = 1.5                # width / height
PARTS_MIN = 2                   # separate ink parts inside the box (one part = one line = the curve itself)
PART_AREA = 5                   # smallest ink part counted, pixels
PAD = 4                         # the box grows by this much on every side
THROUGH_ROWS = 3                # rows on which the trace must be inside the box ...
EDGE_ROWS = 16                  # ... or enter it: rows above and below the box where the trace must be near its columns
EDGE_SIDE = 8                   # (the trace inside the text may be pulled off by the text itself)
BAND = 640                      # rows read at once
BAND_OVERLAP = 96               # rows shared by neighbouring bands
SIDE = 160                      # columns read either side of the trace
MAX_BOXES = 80                  # per curve
_LOOKALIKE = set("Il1|i!/\\-_.,:;'" + chr(96) + " ")      # text made only of these is probably a piece of line


def is_text_like(text: str, conf: float, w: float, h: float) -> bool:
    """The text, confidence and size of one OCR line: is it a believable text box?"""
    t = "".join(text.split())
    n = sum(c.isalnum() for c in t)
    if conf < CONF_MIN or n < CHARS_MIN or n < 0.6 * len(t) or set(t) <= _LOOKALIKE:
        return False
    return HEIGHT_PX[0] <= h <= HEIGHT_PX[1] and w >= WIDTH_MIN and w / max(h, 1.0) >= ASPECT_MIN


def _parts(ink: np.ndarray) -> int:
    import cv2
    n, _, st, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(ink, np.uint8), connectivity=8)
    return int((st[1:, cv2.CC_STAT_AREA] >= PART_AREA).sum())


def available() -> bool:
    from pylogdigitizer import ocr_engines
    return ocr_engines.resolve("auto") == "rapidocr"


def find_text_boxes(ink: np.ndarray, x_rows) -> list[dict]:
    """Text boxes beside the trace: ink = track image (True = ink), x_rows = trace column of every image row
    (NaN = no trace there). Returns [{r0, r1, x0, x1, conf}] in image pixels, padded, sorted by row.
    Memory: one band of rows (a few hundred columns wide) at a time."""
    from pylogdigitizer import ocr_engines
    if ink is None or not available():
        return []
    H, W = ink.shape
    x_rows = np.asarray(x_rows, float)
    out: list[dict] = []
    step = BAND - BAND_OVERLAP
    for a in range(0, max(H - BAND_OVERLAP, 1), step):
        b = min(H, a + BAND)
        xs = x_rows[a:b]; xs = xs[np.isfinite(xs)]
        if len(xs) < THROUGH_ROWS:
            continue
        c0 = int(max(0, xs.min() - SIDE)); c1 = int(min(W, xs.max() + SIDE + 1))
        img = np.where(ink[a:b, c0:c1], 0, 255).astype(np.uint8)
        lo = a + (0 if a == 0 else BAND_OVERLAP // 2); hi = b - (0 if b >= H else BAND_OVERLAP // 2)
        for ln in ocr_engines.rapid_lines(img):
            x0, x1, y0, y1 = ln["x0"], ln["x1"], ln["y0"], ln["y1"]
            if not is_text_like(ln["text"], ln["conf"], x1 - x0, y1 - y0) or not (lo <= a + (y0 + y1) / 2 < hi):
                continue
            ix0, ix1 = int(max(0, x0)), int(min(img.shape[1], x1 + 1)); iy0, iy1 = int(max(0, y0)), int(min(img.shape[0], y1 + 1))
            if _parts(img[iy0:iy1, ix0:ix1] == 0) < PARTS_MIN:
                continue
            out.append(dict(r0=int(max(0, a + y0 - PAD)), r1=int(min(H - 1, a + y1 + PAD)),
                            x0=int(max(0, c0 + x0 - PAD)), x1=int(min(W - 1, c0 + x1 + PAD)), conf=round(float(ln["conf"]), 3),
                            text=str(ln["text"])[:24]))
        del img
    out.sort(key=lambda d: (d["r0"], d["x0"]))
    return out[:MAX_BOXES]


def through_trace(boxes: list[dict], x_rows) -> list[dict]:
    """The boxes the trace runs through: a few rows of it inside the box columns, or the trace coming in just above
    or leaving just below within the box columns (text can pull the trace sideways inside the box)."""
    x = np.asarray(x_rows, float)
    keep = []
    for d in boxes:
        seg = x[d["r0"]:d["r1"] + 1]
        if int(np.sum(np.isfinite(seg) & (seg >= d["x0"]) & (seg <= d["x1"]))) >= THROUGH_ROWS:
            keep.append(d); continue
        for e in (x[max(0, d["r0"] - EDGE_ROWS):d["r0"]], x[d["r1"] + 1:d["r1"] + 1 + EDGE_ROWS]):
            if int(np.sum(np.isfinite(e) & (e >= d["x0"] - EDGE_SIDE) & (e <= d["x1"] + EDGE_SIDE))) >= THROUGH_ROWS:
                keep.append(d); break
    return keep


def row_groups(boxes: list[dict], gap: int) -> list[list[dict]]:
    """Boxes whose rows touch (or lie within gap rows of each other), grouped so they are bridged in one go."""
    groups: list[list[dict]] = []; end = -10 ** 9
    for d in sorted(boxes, key=lambda d: d["r0"]):
        if groups and d["r0"] <= end + gap:
            groups[-1].append(d); end = max(end, d["r1"])
        else:
            groups.append([d]); end = d["r1"]
    return groups


SEED = 10                       # glyph / curve split: ink within this many pixels of where the curve enters or leaves the box is the curve
BAND_GROW = 1.25                # the curve's own ink is the path thickened to this times its half width (+ BAND_PLUS pixels)
BAND_PLUS = 1.5


def entry_exit(d: dict, x_rows):
    """Where the trace enters and leaves one box, as ((row, col), (row, col)) in box pixels: its first and last point inside
    the box, or else its last point above and first point below (clipped to the box columns). None = no trace there."""
    x = np.asarray(x_rows, float); r0, r1, x0, x1 = d["r0"], d["r1"], d["x0"], d["x1"]
    lo = max(0, r0 - EDGE_ROWS); seg = x[lo:r1 + EDGE_ROWS + 1]; rows = np.arange(lo, lo + len(seg))
    inside = np.flatnonzero(np.isfinite(seg) & (rows >= r0) & (rows <= r1) & (seg >= x0) & (seg <= x1))
    if len(inside):
        i, j = inside[0], inside[-1]
        return (float(rows[i] - r0), float(seg[i] - x0)), (float(rows[j] - r0), float(seg[j] - x0))
    up = x[lo:r0]; dn = x[r1 + 1:r1 + 1 + EDGE_ROWS]; up = up[np.isfinite(up)]; dn = dn[np.isfinite(dn)]
    if not len(up) or not len(dn):
        return None
    return (0.0, float(np.clip(up[-1], x0, x1) - x0)), (float(r1 - r0), float(np.clip(dn[0], x0, x1) - x0))


def split_glyphs(crop: np.ndarray, enter, leave):
    """Ink of one box (bool) -> (glyph, curve, half width) or None. The curve is the ink parts that touch the places where the
    trace enters and leaves the box; every other ink part is glyph. half width = thickest the curve's ink is there (pixels)."""
    import cv2
    ink = np.ascontiguousarray(crop, np.uint8); H, W = ink.shape
    n, lab = cv2.connectedComponents(ink, connectivity=8)
    if n <= 1:
        return None
    dt = cv2.distanceTransform(ink, cv2.DIST_L2, 3); ids: set[int] = set(); hw = 0.0
    for r, c in (enter, leave):
        r = int(round(min(max(r, 0), H - 1))); c = int(round(min(max(c, 0), W - 1)))
        sl = (slice(max(r - SEED, 0), min(r + SEED + 1, H)), slice(max(c - SEED, 0), min(c + SEED + 1, W)))
        w = lab[sl]; u = np.unique(w[w > 0])
        if len(u):
            ids.update(int(v) for v in u); hw = max(hw, float(dt[sl].max()))
    if not ids:
        return None
    curve = np.isin(lab, list(ids))
    return ink.astype(bool) & ~curve, curve, max(hw, 1.0)


def spurs(curve: np.ndarray, x_cols, half_width: float):
    """The curve's ink parts away from the traced line: (glyph that is merged with the curve, merged row ranges).
    x_cols = the trace column of every row of the box (NaN = none). Ink within the line's thickness is the curve; the rest
    that hangs on it is glyph stuck to the curve, and the rows where it touches the line are the ones that cannot be separated."""
    import cv2
    H, W = curve.shape; x = np.asarray(x_cols, float); rows = np.flatnonzero(np.isfinite(x))
    if len(rows) < 2:
        return None, []
    band = np.zeros((H, W), np.uint8); rad = half_width * BAND_GROW + BAND_PLUS
    pts = np.stack([np.clip(x[rows], -4 * W, 5 * W), rows], 1).round().astype(np.int32)
    cv2.polylines(band, [pts.reshape(-1, 1, 2)], False, 1, thickness=int(2 * rad + 1))
    k = np.ones((3, 3), np.uint8)
    extra = np.ascontiguousarray(curve & (band == 0), np.uint8)
    extra = cv2.morphologyEx(extra, cv2.MORPH_OPEN, k)                       # slivers along the line's edge are the line itself
    if not extra.any():
        return None, []
    glyph = cv2.dilate(extra, k).astype(bool) & curve & (band == 0)
    touch = (cv2.dilate(glyph.astype(np.uint8), k, iterations=2) > 0) & (band > 0)
    hit = np.flatnonzero(touch.any(1)); ranges: list[tuple[int, int]] = []
    for r in hit:
        a, b = max(int(r) - 1, 0), min(int(r) + 1, H - 1)
        if ranges and a <= ranges[-1][1] + 2:
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], b))
        else:
            ranges.append((a, b))
    return glyph, ranges

