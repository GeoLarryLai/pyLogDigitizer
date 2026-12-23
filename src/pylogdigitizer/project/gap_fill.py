# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Gap fill and anchored re-trace on a traced curve's grid-removed track image.

Fill levels (pipeline setting `fill`):
  traced     confident trace only; empty rows stay empty
  retraced   (default) also re-trace each empty run between its two confident ends, in a corridor along
             the line between them on the grid-removed image (`retrace_gaps`). A re-trace is kept only when
             it stays on ink, does not hug the edge or follow a grid column, keeps the stroke width and stays
             inside the value range of the samples next to the gap (plus 10 % of the curve's span)
  estimated  also estimate what is still empty, up to max_gap_ft (`estimate_gaps`: linear, AR(4) forecast
             from both sides, blended with a ridge regression on the well's other curves = "mix")

The same corridor DP re-traces the stretch around a hand anchor (`retrace_anchors`): the anchor is a hard
waypoint and only its own effect range is re-traced. Wrap marks re-read their depth range one scale width
further out (`apply_wraps`). Source flags: 0 traced, 1 re-traced, 2 estimated.
"""
from __future__ import annotations

import numpy as np

from pylogdigitizer import curve_tracing as ct

MIN_INK, EDGE_FRAC, GRID_FRAC, W_SWITCH, DENS_SWITCH = 0.70, 0.30, 0.5, 0.50, 0.30
HW_BASE, HW_SPREAD, HW_LEN, HW_MIN, HW_MAX = 0.10, 0.5, 0.02, 0.08, 0.45     # corridor half width (share of track, spread, length)
RANGE_TOL = 0.10        # value guard: share of the curve's span allowed outside the samples next to the gap


# ---------------------------------------------------------------------------- scale
def value_to_x(v, sc: dict, W: int):
    v = np.asarray(v, float); a, b = float(sc["left"]), float(sc["right"])
    if sc.get("type") == "log" and min(a, b) > 0:
        with np.errstate(invalid="ignore", divide="ignore"):
            return (np.log10(v) - np.log10(a)) / (np.log10(b) - np.log10(a)) * W
    return (v - a) / (b - a) * W


def x_to_value(x, sc: dict, W: int):
    x = np.asarray(x, float) / W; a, b = float(sc["left"]), float(sc["right"])
    if sc.get("type") == "log" and min(a, b) > 0:
        return 10 ** (np.log10(a) + x * (np.log10(b) - np.log10(a)))
    return a + x * (b - a)


def on_scale(v, sc: dict):
    lo, hi = sorted((float(sc["left"]), float(sc["right"])))
    v = np.asarray(v, float)
    return np.isfinite(v) & (v >= lo) & (v <= hi)


# ---------------------------------------------------------------------------- image helpers
def _under(P, rows, x, tol=1):
    rr = np.clip(np.asarray(rows).astype(int), 0, P.shape[0] - 1); rr2 = np.clip(rr + 1, 0, P.shape[0] - 1)
    xx = np.round(np.nan_to_num(np.asarray(x, float))).astype(int); ok = np.zeros(len(xx), bool)
    for dx in range(-tol, tol + 1):
        c = np.clip(xx + dx, 0, P.shape[1] - 1); ok |= P[rr, c] | P[rr2, c]
    return ok


def _width_at(P, rows, x):
    H, W = P.shape; out = np.zeros(len(x))
    for k, (r, c) in enumerate(zip(np.clip(np.asarray(rows).astype(int), 0, H - 1), np.clip(np.round(np.nan_to_num(x)).astype(int), 0, W - 1))):
        if not P[r, c]:
            for dx in (-1, 1, -2, 2):
                if 0 <= c + dx < W and P[r, c + dx]:
                    c += dx; break
            else:
                continue
        a = c
        while a > 0 and P[r, a - 1]:
            a -= 1
        b = c
        while b < W - 1 and P[r, b + 1]:
            b += 1
        u = r
        while u > 0 and P[u - 1, c]:
            u -= 1
        d = r
        while d < H - 1 and P[d + 1, c]:
            d += 1
        out[k] = min(b - a + 1, d - u + 1)
    return out


def corridor_trace(P, r0: int, r1: int, points, hw: int) -> np.ndarray:
    """Panel x per row r0..r1: the DP path on the image P (ink 0, paper 1, outside the corridor 3) through the
    hard waypoints `points` = [(row, x), ...] (sorted by row, first at r0 and last at r1)."""
    sub = np.asarray(P[r0:r1 + 1], bool); n, W = sub.shape
    pr = np.array([p[0] for p in points], float) - r0; px = np.array([p[1] for p in points], float)
    lin = np.interp(np.arange(n), pr, px)
    cost = np.where(sub, 0.0, 1.0); cost[np.abs(np.arange(W)[None, :] - lin[:, None]) > hw] = 3.0
    anc = [(int(round(r)), int(np.clip(round(x), 0, W - 1))) for r, x in zip(pr, px)]
    return np.asarray(ct.trace(cost, max_step=int(0.3 * W) + 1, smooth=0.02, seg_weight=0.0, anchors=anc,
                               anchor_tol=1, paper_jump=0.14, paper_free=1), float)


# ---------------------------------------------------------------------------- level 2: re-trace the gaps
def retrace_gaps(clean, prow, depth, value, sc: dict, max_gap_ft: float = 20.0) -> tuple[np.ndarray, list]:
    """Re-traced values for the empty runs between confident ends (NaN where not filled) and a log per run."""
    P = np.asarray(clean, bool); W = P.shape[1]; v = np.asarray(value, float); d = np.asarray(depth, float)
    prow = np.asarray(prow, float); out = np.full(len(v), np.nan); log = []
    fin = np.isfinite(v)
    if fin.sum() < 4 or len(prow) != len(v):
        return out, log
    gv = v[fin]; span = float(np.percentile(gv, 95) - np.percentile(gv, 5)) or 1.0
    gridcol = P.mean(axis=0) > 0.5; gridcol = gridcol | np.r_[gridcol[1:], False] | np.r_[False, gridcol[:-1]]
    first, last = int(fin.argmax()), len(v) - 1 - int(fin[::-1].argmax())
    i = first
    while i <= last:
        if fin[i]:
            i += 1; continue
        j = i
        while j <= last and not fin[j]:
            j += 1
        a, b = i, j - 1; i = j
        i0, i1 = a - 1, b + 1
        rec = dict(d0=round(float(d[i0]), 1), d1=round(float(d[i1]), 1))
        if abs(d[i1] - d[i0]) > max_gap_ft:
            rec["result"] = "too long"; log.append(rec); continue
        if not (on_scale(v[i0], sc) and on_scale(v[i1], sc)):
            rec["result"] = "end off scale"; log.append(rec); continue
        r0, r1 = int(prow[i0]), int(prow[i1])
        if r1 - r0 < 2:
            rec["result"] = "too short"; log.append(rec); continue
        x0, x1 = float(value_to_x(v[i0], sc, W)), float(value_to_x(v[i1], sc, W))
        near = v[max(0, i0 - 10):i1 + 11]; near = near[np.isfinite(near)]
        sp_px = abs(float(value_to_x(np.percentile(near, 90), sc, W) - value_to_x(np.percentile(near, 10), sc, W)))
        hw = int(np.clip(HW_BASE * W + HW_SPREAD * sp_px + HW_LEN * (r1 - r0), HW_MIN * W, HW_MAX * W))
        if not P[r0:r1 + 1, max(int(min(x0, x1) - hw), 0):int(max(x0, x1) + hw) + 1].any():
            rec["result"] = "no ink"; log.append(rec); continue
        path = corridor_trace(P, r0, r1, [(r0, x0), (r1, x1)], hw)
        rk = prow[a:b + 1].astype(int); xk = path[np.clip(rk - r0, 0, len(path) - 1)]
        an = [q for q in list(range(max(0, i0 - 3), i0 + 1)) + list(range(i1, min(len(v), i1 + 4))) if on_scale(v[q], sc)]
        xa = value_to_x(v[an], sc, W); ra = prow[an]
        on = float(_under(P, np.arange(r0, r1 + 1), path).mean())
        edge = float(((xk <= 0.03 * W) | (xk >= 0.97 * W - 1)).mean())
        w0 = float(np.median(_width_at(P, ra, xa))); wr = float(np.median(_width_at(P, rk, xk)))
        n0 = float(_under(P, ra, xa).mean()); grid = float(gridcol[np.clip(np.round(path).astype(int), 0, W - 1)].mean())
        fv = x_to_value(xk, sc, W)
        lo, hi = float(np.min(v[an])), float(np.max(v[an]))
        bad = []
        if on < MIN_INK:
            bad.append(f"ink {on:.2f}")
        if edge > EDGE_FRAC:
            bad.append(f"edge {edge:.2f}")
        if grid > GRID_FRAC:
            bad.append(f"grid column {grid:.2f}")
        if abs(wr - w0) > W_SWITCH * max(w0, 1.0):
            bad.append(f"width {wr:.0f} vs {w0:.0f}")
        if abs(on - n0) > DENS_SWITCH and on < n0:
            bad.append(f"density {on:.2f} vs {n0:.2f}")
        if np.nanmin(fv) < lo - RANGE_TOL * span or np.nanmax(fv) > hi + RANGE_TOL * span:
            bad.append("outside the value range next to the gap")
        if bad:
            rec["result"] = "not filled: " + ", ".join(bad)
        else:
            out[a:b + 1] = fv; rec["result"] = "re-traced"
        log.append(rec)
    return out, log


# ---------------------------------------------------------------------------- anchored re-trace and wrap marks
def retrace_anchors(clean, prow, depth, value, sc: dict, anchors, *, cache=None, cache_max: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Re-trace around each 'retrace' point anchor within its own effect range (ft each side): the anchor is a hard
    waypoint, the range ends stay on the current curve. Overlapping ranges are re-traced together.
    Returns (values, changed mask). When cache (an OrderedDict owned by one loaded curve) is provided,
    unchanged disjoint groups reuse their cached output slices bit-for-bit."""
    P = clean if hasattr(clean, "rows") else np.asarray(clean, bool)
    W = int(P.shape[1]); v = np.asarray(value, float).copy(); d = np.asarray(depth, float)
    prow = np.asarray(prow, float); changed = np.zeros(len(v), bool)
    pts = sorted((float(a.depth_ft), float(a.value), float(a.settings.get("effect_ft", 1.0))) for a in anchors)
    if not pts or len(prow) != len(v) or len(v) < 3:
        return v, changed
    groups = []
    for p in pts:
        if groups and p[0] - p[2] <= groups[-1]["hi"]:
            groups[-1]["pts"].append(p); groups[-1]["hi"] = max(groups[-1]["hi"], p[0] + p[2])
        else:
            groups.append(dict(lo=p[0] - p[2], hi=p[0] + p[2], pts=[p]))
    rows_of = lambda dd: float(np.interp(dd, d, prow))
    sc_key = (float(sc["left"]), float(sc["right"]), sc.get("type")) if cache is not None else None
    for g in groups:
        m = (d >= g["lo"]) & (d <= g["hi"])
        if not m.any():
            continue
        idx = np.flatnonzero(m); a, b = int(idx[0]), int(idx[-1])
        key = None
        if cache is not None:
            v_a = float(v[a]) if np.isfinite(v[a]) else None
            v_b = float(v[b]) if np.isfinite(v[b]) else None
            key = (a, b, v_a, v_b, tuple(g["pts"]), sc_key, W)
            hit = cache.get(key)
            if hit is not None:
                cache.move_to_end(key)
                if hit[0] == "slice":
                    _, ha, hb, vals = hit
                    v[ha:hb + 1] = vals; changed[ha:hb + 1] = True
                else:
                    for k, val in hit[1]:
                        v[k] = val; changed[k] = True
                continue
        way = []
        for k in (a, b):                                  # range ends on the current curve (when it is there and on scale)
            if on_scale(v[k], sc):
                way.append((float(prow[k]), float(value_to_x(v[k], sc, W))))
        for dd, val, _ in g["pts"]:
            way.append((rows_of(dd), float(np.clip(value_to_x(val, sc, W), 0, W - 1))))
        way.sort()
        r0, r1 = int(round(min(prow[a], way[0][0]))), int(round(max(prow[b], way[-1][0])))
        if r1 - r0 < 1:
            pts_out = []
            for dd, val, _ in g["pts"]:
                k = int(np.argmin(np.abs(d - dd))); v[k] = val; changed[k] = True
                pts_out.append((k, val))
            if cache is not None:
                cache[key] = ("points", tuple(pts_out))
                if len(cache) > cache_max:
                    cache.popitem(last=False)
            continue
        way = [(float(np.clip(r, r0, r1)), x) for r, x in way]
        way[0] = (float(r0), way[0][1]); way[-1] = (float(r1), way[-1][1])
        spread = max(abs(w[1] - way[0][1]) for w in way)
        hw = int(np.clip(HW_BASE * W + HW_SPREAD * spread, HW_MIN * W, HW_MAX * W))
        path = corridor_trace(P, r0, r1, way, hw)
        xk = path[np.clip(prow[a:b + 1].astype(int) - r0, 0, len(path) - 1)]
        vals = np.asarray(x_to_value(xk, sc, W), float)
        v[a:b + 1] = vals; changed[a:b + 1] = True
        if cache is not None:
            cached_vals = vals.copy()
            cached_vals.setflags(write=False)
            cache[key] = ("slice", a, b, cached_vals)
            if len(cache) > cache_max:
                cache.popitem(last=False)
    return v, changed


def apply_wraps(value, x, depth, sc: dict, W: int, marks, clean=None, prow=None, max_jump: float = 0.4) -> np.ndarray:
    """Wrap marks: in each marked depth range the value is read one scale width further out from the traced x
    (side 'right' = past the right edge, re-entering from the left; 'left' the other way). Where the trace was
    parked at a track edge inside the range (a short wrap the tracer did not follow), the wrapped ink in the
    grid-removed image is read instead: the ink piece nearest the curve's path one width further out."""
    v = np.asarray(value, float).copy(); x = np.asarray(x, float).copy(); d = np.asarray(depth, float)
    if len(x) != len(v):
        return v
    a_, b_ = float(sc["left"]), float(sc["right"])
    P = None if clean is None or prow is None or len(prow) != len(v) else (clean if hasattr(clean, "rows") else np.asarray(clean, bool))
    edge = max(3.0, 0.02 * W)
    for a in marks:
        m = (d >= a.depth_ft) & (d <= a.depth_end_ft) & np.isfinite(x)
        sgn = 1.0 if a.settings.get("side", "right") == "right" else -1.0
        ks = np.flatnonzero(m)
        if P is not None and len(ks):
            k0 = ks[0] - 1
            prev = x[k0] if k0 >= 0 and np.isfinite(x[k0]) else (W - 1 if sgn > 0 else 0.0)
            for k in ks:
                parked = x[k] <= edge or x[k] >= W - 1 - edge
                if not parked:
                    prev = x[k] + sgn * W; continue
                row = P[int(np.clip(prow[k], 0, len(P) - 1))]
                dd = np.diff(np.r_[0, row.astype(np.int8), 0]); c = (np.flatnonzero(dd == 1) + np.flatnonzero(dd == -1) - 1) / 2.0
                c = c[(c > edge) & (c < W - 1 - edge)]
                if not len(c):
                    continue
                u = c + sgn * W; j = int(np.argmin(np.abs(u - prev)))
                if abs(u[j] - prev) <= max_jump * W:
                    x[k] = c[j]; prev = u[j]
        main = x_to_value(x[m], sc, W)
        if sc.get("type") == "log" and min(a_, b_) > 0:
            v[m] = main * (b_ / a_) ** sgn
        else:
            v[m] = main + sgn * (b_ - a_)
    return v


# ---------------------------------------------------------------------------- level 3: estimated values (mix)
def _ar_forecast(x, n: int, p: int = 4):
    """Forecast n steps after series x with a small AR(p) model (least squares). None if x is too short."""
    x = np.asarray(x, float)
    if len(x) < 4 * p + 4:
        return None
    mu = x.mean(); y = x - mu
    X = np.array([y[i - p:i][::-1] for i in range(p, len(y))]); t = y[p:]
    coef = np.linalg.solve(X.T @ X + 1e-6 * np.eye(p) * max(float(np.var(y)), 1e-9) * len(t), X.T @ t)
    hist = list(y[-p:][::-1]); out = []
    for _ in range(n):
        out.append(float(np.dot(coef, hist[:p]))); hist.insert(0, out[-1])
    lo, hi = x.min(), x.max(); r = hi - lo
    return np.clip(mu + np.array(out), lo - 0.25 * r, hi + 0.25 * r)


def _log_ok(name: str, x) -> bool:
    """log10 space only for resistivity curves that are positive with a wide range"""
    from pylogdigitizer.project.curve_rules import family_of
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return bool(len(x) > 5 and (x > 0).all() and x.max() / x.min() > 30) and (not name or family_of(name) == "RES")


def _fit_cross(y, X, lam: float = 1.0):
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    if ok.sum() < 60:
        return None
    Xo, yo = X[ok], y[ok]
    mu, sd = Xo.mean(axis=0), Xo.std(axis=0) + 1e-9
    Z = (Xo - mu) / sd; ym = yo.mean()
    coef = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (yo - ym))
    pred = Z @ coef + ym
    r2 = 1.0 - float(((yo - pred) ** 2).sum() / max(((yo - ym) ** 2).sum(), 1e-12))
    return dict(mu=mu, sd=sd, coef=coef, ym=float(ym), r2=r2)


def estimate_gaps(v, step_ft: float, max_gap_ft: float = 20.0, others: dict | None = None, name: str = "",
                  context: int = 60) -> np.ndarray:
    """Fill the gaps (NaN runs up to max_gap_ft) of one curve on a regular grid with the "mix" method: an AR(4)
    forecast from each side blended across the gap; where the well's other curves exist, a ridge regression on them
    is blended in with weight R2 (at most 0.7); linear when there is too little data."""
    v = np.asarray(v, float).copy(); fin = np.isfinite(v); good = np.flatnonzero(fin)
    if len(good) < 2:
        return v
    log_y = _log_ok(name, v)
    w = np.log10(np.where(fin, v, np.nan)) if log_y else v.copy(); w0 = w.copy()
    tf = {}
    for k, o in (others or {}).items():
        o = np.asarray(o, float)
        if len(o) == len(v) and np.isfinite(o).sum() > 60:
            tf[k] = np.log10(np.where(o > 0, o, np.nan)) if _log_ok(k, o) else o
    models: dict = {}
    for a, b in zip(good[:-1], good[1:]):
        n = b - a - 1
        if n < 1 or (b - a) * step_ft > max_gap_ft:
            continue
        idx = np.arange(a + 1, b)
        base = np.interp(idx, [a, b], [w[a], w[b]])
        left = w[max(0, a - context):a + 1]; left = left[np.isfinite(left)]
        right = w[b:b + context + 1]; right = right[np.isfinite(right)][::-1]
        f, g = _ar_forecast(left, n), _ar_forecast(right, n)
        if f is not None and g is not None:
            t = np.arange(1, n + 1) / (n + 1); base = (1 - t) * f + t * g[::-1]
        if tf:
            span = np.arange(a, b + 1)
            have = sorted(k for k, o in tf.items() if np.isfinite(o[span]).all())
            if have:
                key = ",".join(have)
                if key not in models:
                    models[key] = _fit_cross(w0, np.column_stack([tf[k] for k in have]))
                m = models[key]
                if m is not None:
                    Xs = np.column_stack([tf[k][span] for k in have])
                    pr = ((Xs - m["mu"]) / m["sd"]) @ m["coef"] + m["ym"]
                    ramp = np.interp(idx, [a, b], [w[a] - pr[0], w[b] - pr[-1]])
                    wt = min(0.7, max(0.0, m["r2"])); base = (1 - wt) * base + wt * (pr[1:-1] + ramp)
        w[a + 1:b] = base
    out = 10 ** w if log_y else w
    return np.where(np.isfinite(v), v, np.where(np.isfinite(w), out, np.nan))
