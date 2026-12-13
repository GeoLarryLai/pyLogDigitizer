# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Hybrid trace (H), the default tracer from 0.6.0.

1. The stiff trace: the dynamic-programming (DP) tracer with stronger smoothing per curve family
   (:data:`STIFF_SMOOTH`) and a softer preference for the header's line style (`prefer_cost` 0.35).
   It rarely jumps to another curve, but it cuts the tips off sharp spikes.
2. Only where the stiff trace is unsure (its path runs over blank paper or is empty) the stretch is
   traced again with the ink-aware cost (:func:`ink_trace`), its ends pinned to the stiff trace.
   Ink-aware cost: sideways moves are charged mostly when they cross blank paper (the DP's
   paper-jump term), so the path can follow a spike along its ink; short gaps along a row (dots,
   dashes) count as ink; the outermost columns cost a little more, so the path does not hug the edge.
3. Each run where the two traces disagree (by more than 12 % of the curve's value span) is
   classified. It is a JUMP to other ink, and the stiff trace is kept, when it lasts longer than
   15 ft, hugs a track or wrap edge for more than 30 % of its rows, or the stroke width (more than
   50 %) or ink density (more than 0.30) changes against the agreeing trace next to it. Anything else
   is a SPIKE, and the ink-aware trace is kept there.

The DP itself is unchanged (Rust core, with its paper-jump term); the ink-aware cost is a cheap
per-cell NumPy rewrite of the cost map before the DP runs, so no core change is needed.
"""
from __future__ import annotations

import re
import time

import numpy as np

from pylogdigitizer import curve_tracing as ct

#: smoothing of the stiff trace per curve family (and for other curves)
STIFF_SMOOTH = dict(GR=0.065, DT=0.142, RES=0.142, SP=0.044)
STIFF_SMOOTH_OTHER = 0.142
STIFF_PREFER_COST = 0.35
#: ink-aware cost: smoothing share, edge cost, edge columns, short-gap closing (DP columns)
INK_COST = dict(smooth_frac=0.15, edge=0.2, edge_cols=3, gap=2)
#: hybrid rules
HYBRID = dict(depart_frac=0.12, jump_ft=15.0, edge_frac=0.30, width_change=0.50, dens_change=0.30,
              merge_ft=1.0, side_ft=4.0, pad_ft=3.0, unsure_cost=0.8, dens_rows=15)


def family(name: str) -> str | None:
    """GR / SP / DT / RES from a curve name (None when unknown)."""
    n = re.sub(r"[^A-Z]", "", (name or "").upper())
    if not n:
        return None
    if n.startswith(("GR", "GAM", "CGR", "SGR")):
        return "GR"
    if n.startswith(("DT", "AC", "SON", "DELT")):
        return "DT"
    if n.startswith("SP"):
        return "SP"
    if n.startswith(("IL", "LL", "RES", "RT", "RILD", "RILM", "SN", "LN", "LAT", "MSFL", "SFL", "NORM", "IND")):
        return "RES"
    return None


def stiff_trace_kw(name_or_family: str | None) -> dict:
    """Tracer settings of the stiff trace for a curve (name or family)."""
    fam = name_or_family if name_or_family in STIFF_SMOOTH else family(name_or_family or "")
    return dict(smooth=STIFF_SMOOTH.get(fam, STIFF_SMOOTH_OTHER), prefer_cost=STIFF_PREFER_COST)


def _close_gaps(ink: np.ndarray, g: int) -> np.ndarray:
    w = ink.shape[1]; closed = ink.copy()
    for L in range(1, g + 1):
        if w <= L + 1:
            break
        cond = ink[:, :w - (L + 1)] & ink[:, L + 1:]
        for t in range(1, L + 1):
            closed[:, t:w - (L + 1) + t] |= cond
    return closed


def ink_cost(cost: np.ndarray) -> np.ndarray:
    """The cost map rewritten for the ink-aware trace (see the module notes)."""
    c = np.array(cost, np.float64, copy=True)
    ink = c < 0.99
    c[_close_gaps(ink, INK_COST["gap"]) & ~ink] = 0.98      # gap cells along ink: not paper for the jump term
    e = INK_COST["edge_cols"]
    if c.shape[1] > 4 * e:
        c[:, :e] += INK_COST["edge"]; c[:, -e:] += INK_COST["edge"]
    return c


def ink_trace(cost, max_step=3, smooth=0.1, seg_weight=0.0, anchors=None, anchor_tol=2, use=None,
              labels=None, switch_cost=0.0, paper_jump=0.0, paper_free=0):
    """:func:`curve_tracing.trace` with the ink-aware cost (same arguments)."""
    return ct.trace(ink_cost(cost), max_step=max_step, smooth=smooth * INK_COST["smooth_frac"], seg_weight=seg_weight,
                    anchors=anchors, anchor_tol=anchor_tol, use=use, labels=labels, switch_cost=switch_cost,
                    paper_jump=max(float(paper_jump), float(smooth)), paper_free=max(int(paper_free), 1))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    e = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask, np.int8), 0]))
    return [(int(a), int(b) - 1) for a, b in zip(e[::2], e[1::2])]


def _under(pan: np.ndarray, prow: np.ndarray, x: np.ndarray, tol: int = 1) -> np.ndarray:
    H, W = pan.shape; ok = np.zeros(len(x), bool); fin = np.isfinite(x)
    rr = np.clip(prow, 0, H - 1); rr2 = np.clip(prow + 1, 0, H - 1); xx = np.round(np.nan_to_num(x)).astype(int)
    for dx in range(-tol, tol + 1):
        c = np.clip(xx + dx, 0, W - 1); ok |= pan[rr, c] | pan[rr2, c]
    return ok & fin


def _widths(pan: np.ndarray, prow: np.ndarray, x: np.ndarray, idx) -> dict:
    """Stroke width (px) at the trace point of the given rows: the smaller of the horizontal and vertical ink run."""
    H, W = pan.shape; out = {}
    for k in idx:
        if not np.isfinite(x[k]):
            out[k] = 0.0; continue
        r, c = int(np.clip(prow[k], 0, H - 1)), int(np.clip(round(x[k]), 0, W - 1))
        if not pan[r, c]:
            for dx in (-1, 1, -2, 2):
                if 0 <= c + dx < W and pan[r, c + dx]:
                    c += dx; break
            else:
                out[k] = 0.0; continue
        a = c
        while a > 0 and pan[r, a - 1]:
            a -= 1
        b = c
        while b < W - 1 and pan[r, b + 1]:
            b += 1
        u = r
        while u > 0 and pan[u - 1, c]:
            u -= 1
        d = r
        while d < H - 1 and pan[d + 1, c]:
            d += 1
        out[k] = float(min(b - a + 1, d - u + 1))
    return out


def classify(depth, v_stiff, v_ink, x_ink, pan, prow, edge, in_span) -> tuple[np.ndarray, list[dict]]:
    """Rows where the ink-aware trace is kept (bool) and one record per disagreeing run."""
    H_ = HYBRID; n = len(depth)
    g, pv = np.asarray(v_stiff, float), np.asarray(v_ink, float)
    keep = in_span.copy()                 # H is the ink-aware trace in the re-traced spans (also where it is empty)
    gf = g[np.isfinite(g)]
    if len(gf) < 10:
        return keep, []
    thr = H_["depart_frac"] * (np.percentile(gf, 95) - np.percentile(gf, 5))
    pv_ok, g_ok = np.isfinite(pv), np.isfinite(g)
    dep = in_span & ((pv_ok & g_ok & (np.abs(pv - g) > thr)) | (pv_ok & ~g_ok))
    out = []
    emp: list[list[int]] = []              # the ink-aware trace is empty where the stiff one has values: a long run is a jump
    for k in np.flatnonzero(in_span & g_ok & ~pv_ok):
        if emp and abs(depth[k] - depth[emp[-1][1]]) <= H_["merge_ft"]:
            emp[-1][1] = int(k)
        else:
            emp.append([int(k), int(k)])
    for a, b in emp:
        L = abs(depth[b] - depth[a])
        if L > H_["jump_ft"]:
            keep[a:b + 1] = False
            out.append(dict(depth=(round(float(min(depth[a], depth[b])), 1), round(float(max(depth[a], depth[b])), 1)),
                            ft=round(float(L), 1), kind="jump", why="long, ink-aware trace empty"))
    runs: list[list[int]] = []
    for k in np.flatnonzero(dep):
        if runs and abs(depth[k] - depth[runs[-1][1]]) <= H_["merge_ft"]:
            runs[-1][1] = int(k)
        else:
            runs.append([int(k), int(k)])
    if not runs:
        return keep, out
    dens = np.convolve(_under(pan, prow, x_ink, 1).astype(float), np.ones(H_["dens_rows"]) / H_["dens_rows"], mode="same")
    agree = pv_ok & ~dep
    for a, b in runs:
        d0, d1 = depth[a], depth[b]; L = abs(d1 - d0)
        lo, hi = min(d0, d1), max(d0, d1)
        side = agree & (((depth >= lo - H_["side_ft"]) & (depth < lo)) | ((depth > hi) & (depth <= hi + H_["side_ft"])))
        if side.sum() < 3:
            side = agree & in_span
        si = np.flatnonzero(side)[:200]
        wd = _widths(pan, prow, x_ink, list(range(a, b + 1)) + list(si))
        w0 = float(np.median([wd[k] for k in si])) if len(si) else 2.0
        n0 = float(np.median(dens[si])) if len(si) else 1.0
        wr = np.array([wd[k] for k in range(a, b + 1)])
        why = []
        if L > H_["jump_ft"]:
            why.append("long")
        if float(edge[a:b + 1].mean()) > H_["edge_frac"]:
            why.append("edge")
        if abs(float(np.median(wr)) - w0) > H_["width_change"] * max(w0, 1.0):
            why.append("stroke width")
        if abs(float(np.median(dens[a:b + 1])) - n0) > H_["dens_change"]:
            why.append("line style")
        s0 = a
        if why:
            if L > 3.0:          # the jump starts at the first 3 rows in a row that hug an edge or change width / line style
                bad = edge[a:b + 1] | (np.abs(wr - w0) > H_["width_change"] * max(w0, 1.0)) | (np.abs(dens[a:b + 1] - n0) > H_["dens_change"])
                for q in range(len(bad) - 2):
                    if bad[q] and bad[q + 1] and bad[q + 2]:
                        s0 = a + q; break
            keep[s0:b + 1] = False
        out.append(dict(depth=(round(float(lo), 1), round(float(hi), 1)), ft=round(float(L), 1),
                        kind="jump" if why else "spike", why="+".join(why)))
    return keep, out


def unsure_spans(s) -> tuple[list[tuple[int, int]], np.ndarray]:
    """DP-row spans where the stiff trace runs over blank paper or is empty, padded and merged."""
    T = s.T; P = np.clip(np.asarray(T["path_padded"]).astype(int), 0, T["cost"].shape[1] - 1); h = len(P)
    on = np.asarray(T["cost"])[np.arange(h), P]
    bad = on >= HYBRID["unsure_cost"]
    if T.get("null") is not None:
        rows = np.asarray(T["rows"], float); nul = np.asarray(T["null"], bool)[:len(rows)]
        k = np.clip(np.round((rows[nul] - T["row0"]) / T["fy"] - 0.5).astype(int), 0, h - 1)
        bad[k] = True
    ppf = s.dm.px_per_ft if s.dm is not None else (T.get("params") or {}).get("px_per_ft") or 10.0
    pad = max(1, int(round(HYBRID["pad_ft"] * float(ppf) / T["fy"])))
    grown = np.convolve(bad.astype(float), np.ones(2 * pad + 1), mode="same") > 0
    spans = []
    for ia, ib in s._present_dp_ranges():
        sub = grown.copy(); sub[:ia] = False; sub[ib + 1:] = False
        spans += _runs(sub)
    m = np.zeros(h, bool)
    for a, b in spans:
        m[a:b + 1] = True
    return spans, m


def apply_hybrid(s) -> dict:
    """Turn the stiff trace of an AssistedSession into H (in place). Returns run statistics."""
    from pylogdigitizer.workflows import color_curve_values
    t0 = time.time()
    T = s.T
    if T is None or "cost" not in T or "path_padded" not in T or s.dm is None:
        return dict(skipped="no DP trace or depth")
    spans, dpm = unsure_spans(s)
    stats = dict(spans=len(spans), retraced_frac=round(float(dpm.mean()), 3), runs=0, spikes=0, jumps=0)
    if not spans:
        stats["short_wraps"] = fix_short_wraps(s)
        stats["secs"] = round(time.time() - t0, 2); return stats
    base = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in T.items()}
    vals0, wraps0 = (None if s.values is None else np.array(s.values, float)), list(s.wraps)
    v_stiff = np.asarray(color_curve_values(s)[1], float)
    s.retrace_spans(spans, trace_fn=ink_trace)
    TI = s.T; vals_ink = np.array(s.values, float)
    v_ink = np.asarray(color_curve_values(s)[1], float)
    s.T, s.values, s.wraps = base, vals0, wraps0
    rows = np.asarray(TI["rows"], float); n = len(rows); h = len(base["path_padded"])
    if len(v_ink) != n or len(v_stiff) != n:
        stats["skipped"] = "length mismatch"; return stats
    dpk = np.clip(np.round((rows - TI["row0"]) / TI["fy"] - 0.5).astype(int), 0, h - 1)
    in_span = dpm[dpk]
    pan = np.asarray(TI.get("traced_panel") if TI.get("traced_panel") is not None else s.pan).astype(bool)
    prow = np.round(rows - TI["row0"]).astype(int)
    x_ink = np.asarray(TI["x"], float)
    W = pan.shape[1]
    edge = (x_ink <= 0.03 * W) | (x_ink >= 0.97 * W - 1)
    for k_ in ("off_left", "off_right"):
        if TI.get(k_) is not None and len(TI[k_]) == n:
            edge |= np.asarray(TI[k_], bool)
    keep, runs = classify(np.asarray(s.dm(rows), float), v_stiff, v_ink, x_ink, pan, prow, edge, in_span)
    stats.update(runs=len(runs), spikes=sum(r["kind"] == "spike" for r in runs), jumps=sum(r["kind"] == "jump" for r in runs),
                 jump_runs=[r for r in runs if r["kind"] == "jump"][:30])
    if keep.any():
        dmask = np.zeros(h, bool); dmask[dpk[keep]] = True
        Tn = dict(base)
        for k, v in TI.items():
            if not isinstance(v, np.ndarray) or v.ndim != 1:
                continue
            if len(v) == n:
                old = np.asarray(Tn[k]).copy() if isinstance(Tn.get(k), np.ndarray) and len(Tn[k]) == n else np.zeros(n, v.dtype)
                old = old.astype(np.result_type(old.dtype, v.dtype)); old[keep] = v[keep]; Tn[k] = old
            elif len(v) == h and h != n:
                old = np.asarray(Tn[k]).copy() if isinstance(Tn.get(k), np.ndarray) and len(Tn[k]) == h else v.copy()
                old[dmask] = v[dmask]; Tn[k] = old
        s.T = Tn                     # the rows outside the kept runs are the stiff trace, unchanged
        s._update_values(recheck=False)
    stats["short_wraps"] = fix_short_wraps(s)
    stats["secs"] = round(time.time() - t0, 2)
    return stats


def fix_short_wraps(s, max_ft: float = 1.0) -> int:
    """A short wrap: the curve goes past the edge, is drawn back from the other side for a foot or two and
    returns. The tracer can lose the wrapped flag for the last rows of such a stretch and read them on the main
    scale (e.g. 10 instead of 110). A row next to a wrapped reading (within max_ft) whose backup reading
    continues that reading much better than its main reading is read on the backup scale. Returns the rows changed."""
    from pylogdigitizer import scale_calibration as sc
    T = s.T; scl = s.scale
    if T is None or T.get("wrapped") is None or not scl.get("backup") or s.dm is None or s.values is None:
        return 0
    rows = np.asarray(T["rows"], float); x = np.asarray(T["x"], float); v = np.array(s.values, float)
    wr = np.array(T["wrapped"], bool); n = len(rows)
    if len(x) != n or len(v) != n or len(wr) != n:
        return 0
    mk = sc.log_scale if scl["type"] == "log" else sc.linear_scale
    W = s.width; back = mk(0, W, *scl["backup"]); main = mk(0, W, scl["left"], scl["right"])
    side = scl.get("wrap_side") or "right"
    d = np.asarray(s.dm(rows), float); changed = 0
    for order in (range(n), range(n - 1, -1, -1)):       # forward and backward along the depth
        last_d, last_v = None, None
        for k in order:
            if not np.isfinite(v[k]) or not np.isfinite(x[k]):
                continue
            if wr[k]:
                last_d, last_v = d[k], v[k]; continue
            reentry = x[k] < 0.5 * W if side == "right" else x[k] > 0.5 * W
            if last_d is not None and abs(d[k] - last_d) <= max_ft and reentry:
                vb, vm = float(back(x[k])), float(main(x[k]))
                if abs(vb - last_v) < 0.25 * abs(vm - last_v):
                    v[k] = vb; wr[k] = True; changed += 1
                    last_d, last_v = d[k], vb; continue
            last_d = last_v = None
    if changed:
        T["wrapped"] = wr; s._update_values(recheck=False)
    return changed
