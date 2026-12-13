# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Quality check of traced curves (no reference LAS needed). Nothing is changed or removed: samples are only flagged.

Flags per sample: NaN no value, 0 traced, 1 filled, 2 spike, 3 jump, 4 excursion, 5 copies another curve.
Each curve gets metrics, a score 0-100 and a grade (A >= 80, B >= 60, C below); the score orders the review queue.
"""
from __future__ import annotations

import numpy as np

from pylogdigitizer.project.curve_rules import family_of

QC_VERSION = 1
FLAG_TEXT = {0: "traced", 1: "filled", 2: "spike (traced, suspect)", 3: "jump (traced, next to a level shift)",
             4: "excursion (a block between two big steps: the tracer is probably on another curve)",
             5: "copies another curve (same wiggles: one of them is probably traced on the other's line)"}


def _is_log(x) -> bool:
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return bool(len(x) > 5 and (x > 0).all() and x.max() / x.min() > 30)


def _fam(name, family):
    return family or family_of(name)


def _log_ok(name: str, x, family=None) -> bool:
    """log10 space only for resistivity curves that are positive with a wide range"""
    return _is_log(x) and _fam(name, family) == "RES"


def qc_curve(name: str, raw, filled=None, step_ft: float = 0.5, family: str | None = None, spike_k: float = 6.0,
             spike_run: int = 4, spike_window: int = 5):
    """Look at one curve. Returns (flags, metrics). Works on log10(value) for resistivity, the value otherwise.
    Step scale s = robust spread (MAD) of the step between neighbouring traced samples; a step is big when it is
    more than max(spike_k * s, 3x for log / 8 % of the 1-99 % range for linear).
    spike = a short run (<= spike_run samples) far from the median of its +-spike_window neighbours.
    jump = a big step that is not part of a spike (a bed boundary, or the tracer changing line).
    excursion = a big step followed within ~600 ft by a big step back to the old level."""
    raw = np.asarray(raw, float)
    n = len(raw)
    fill_arr = raw if filled is None else np.asarray(filled, float)
    flags = np.full(n, np.nan)
    flags[np.isfinite(fill_arr)] = 1
    fin = np.isfinite(raw)
    flags[fin] = 0
    idx = np.flatnonzero(fin)
    m = dict(curve=name, n_samples=n, n_traced=int(len(idx)), valid_frac=0.0, filled_frac=0.0, longest_gap_ft=None,
             n_spikes=0, spikes_per_1000ft=0.0, n_jumps=0, jumps_per_1000ft=0.0, n_big_jumps=0, big_jumps_per_1000ft=0.0,
             n_excursions=0, excursion_frac=0.0, copy_frac=0.0, copy_partner="", range_ok=True, span_ft=0.0)
    if len(idx) < 20:
        return flags, m
    span = int(idx[-1] - idx[0] + 1)
    have = np.isfinite(fill_arr[idx[0]:idx[-1] + 1])
    gaps = np.diff(np.flatnonzero(np.r_[True, have, True]))
    m.update(span_ft=round(span * step_ft, 1), valid_frac=round(len(idx) / span, 3),
             filled_frac=round(float((have.sum() - len(idx)) / span), 3),
             longest_gap_ft=round(float(max(gaps.max() - 1, 0) * step_ft), 1))
    log = _log_ok(name, raw, family)
    y = np.log10(raw[idx]) if log else raw[idx]
    adj = np.diff(idx) <= 2
    near = np.diff(idx) <= max(2, int(round(20.0 / step_ft)))
    d = np.diff(y)[adj]
    p1, p99 = np.percentile(y, [1, 99]); rng = max(float(p99 - p1), 1e-9)
    s = max(1.4826 * float(np.median(np.abs(d - np.median(d)))) if len(d) else 0.0, 0.01 * rng, 1e-6)
    thr = max(spike_k * s, np.log10(3.0) if log else 0.08 * rng)
    k = spike_window
    pad = np.pad(y, (k, k), mode="edge")
    med = np.median(np.lib.stride_tricks.sliding_window_view(pad, 2 * k + 1), axis=1)
    dev = y - med
    cand = np.abs(dev) > thr
    spike = np.zeros(len(y), bool)
    i = 0
    while i < len(y):
        if cand[i]:
            j = i
            while j + 1 < len(y) and cand[j + 1] and np.sign(dev[j + 1]) == np.sign(dev[i]) and idx[j + 1] - idx[j] <= 2:
                j += 1
            if j - i + 1 <= spike_run:
                spike[i:j + 1] = True
            i = j + 1
        else:
            i += 1
    dy = np.diff(y)
    jstep = near & (np.abs(dy) > thr) & ~spike[:-1] & ~spike[1:]
    big = jstep & (np.abs(dy) >= (1.0 if log else 0.5 * rng))
    jump = np.zeros(len(y), bool)
    jump[:-1] |= jstep; jump[1:] |= jstep
    flags[idx[jump & ~spike]] = 3
    flags[idx[spike]] = 2
    exc = np.zeros(len(y), bool); n_exc = 0
    bi = np.flatnonzero(big)
    last_end = -1
    for a, b in zip(bi[:-1], bi[1:]):
        if a <= last_end or np.sign(dy[a]) == np.sign(dy[b]) or not (20 <= b - a <= int(600.0 / step_ft)):
            continue
        before = np.median(y[max(0, a - 9):a + 1]); after = np.median(y[b + 1:b + 11])
        if abs(after - before) < 0.8 * min(abs(dy[a]), abs(dy[b])):
            exc[a + 1:b + 1] = True; n_exc += 1; last_end = b
    flags[idx[exc & ~spike]] = 4
    n_sp = int((spike & ~np.r_[False, spike[:-1]]).sum()); n_ju = int(jstep.sum()); n_bg = int(big.sum())
    ft = max(m["span_ft"], 1.0)
    fam = _fam(name, family)
    v = raw[idx]
    ok = True
    if fam == "GR":
        ok = bool(np.median(v) >= 0 and np.percentile(v, 99) < 500)
    elif fam == "SP":
        ok = bool(abs(np.median(v)) < 250)
    elif fam == "RES":
        ok = bool((v > 0).all() and np.percentile(v, 99) < 10000)
    elif fam == "DT":
        ok = bool(20 <= np.median(v) <= 250)
    m.update(n_spikes=n_sp, spikes_per_1000ft=round(n_sp / ft * 1000, 1), n_jumps=n_ju,
             jumps_per_1000ft=round(n_ju / ft * 1000, 1), n_big_jumps=n_bg, big_jumps_per_1000ft=round(n_bg / ft * 1000, 1),
             n_excursions=n_exc, excursion_frac=round(float(exc.sum() / len(y)), 3), range_ok=ok)
    return flags, m


def qc_cross(raws: dict, step_ft: float = 0.5, families: dict | None = None, win_ft: float = 80.0, r_min: float = 0.85,
             min_ft: float = 40.0) -> dict:
    """Curves of one well that follow each other: in an ~80 ft window the sample-to-sample changes of two curves
    correlate |r| >= 0.85 (real different curves rarely pass 0.6). It cannot say which one is wrong, so both are
    marked. Returns {name: (bool mask, [partner names])}."""
    families = families or {}
    W = int(round(win_ft / step_ft)); S = max(1, W // 8); need = int(round(min_ft / step_ft))
    ys = {}
    for k, a in raws.items():
        a = np.asarray(a, float)
        ys[k] = np.log10(np.where(a > 0, a, np.nan)) if _log_ok(k, a, families.get(k)) else a
    out = {k: (np.zeros(len(np.asarray(a)), bool), []) for k, a in raws.items()}
    names = list(raws)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = ys[names[i]], ys[names[j]]
            for s0 in range(0, len(a) - W + 1, S):
                sl = slice(s0, s0 + W)
                idx = np.flatnonzero(np.isfinite(a[sl]) & np.isfinite(b[sl]))
                if len(idx) < need + 1:
                    continue
                adj = np.diff(idx) == 1
                da, db = np.diff(a[sl][idx])[adj], np.diff(b[sl][idx])[adj]
                if len(da) < need or da.std() < 1e-6 or db.std() < 1e-6:
                    continue
                if abs(np.corrcoef(da, db)[0, 1]) >= r_min:
                    for k, o in ((names[i], names[j]), (names[j], names[i])):
                        out[k][0][sl] = True
                        if o not in out[k][1]:
                            out[k][1].append(o)
    return out


def qc_curves(raw: dict, filled: dict | None = None, step_ft: float = 0.5, families: dict | None = None) -> dict:
    """qc_curve for every curve of one well plus the cross-curve check (flag 5). Returns {name: (flags, metrics)}."""
    families = families or {}
    res = {k: qc_curve(k, raw[k], None if filled is None else filled.get(k), step_ft, families.get(k)) for k in raw}
    if len(raw) > 1:
        for k, (mask, partners) in qc_cross(raw, step_ft, families).items():
            fl, m = res[k]
            hit = mask & np.isin(fl, (0, 3, 4)) & np.isfinite(np.asarray(raw[k], float))
            if hit.any():
                fl[hit] = 5
                m.update(copy_frac=round(float(hit.sum() / max(m["n_traced"], 1)), 3), copy_partner=",".join(partners))
    return res


def qc_score(m: dict, scale_guessed: bool = False, name_guessed: bool = False) -> tuple[float, str]:
    """0-100 and a grade from the metrics of one curve: coverage, long gaps, level jumps, spikes, a scale that was
    not read from the print, an odd value range. A >= 80, B >= 60, C below."""
    if m["n_traced"] < 20:
        return 0.0, "C"
    sc = 100.0
    sc -= 45.0 * (1.0 - m["valid_frac"])
    sc -= min(15.0, (m["longest_gap_ft"] or 0.0) / 20.0)
    sc -= min(30.0, m["big_jumps_per_1000ft"] * 8.0)
    sc -= min(25.0, 100.0 * m.get("excursion_frac", 0.0))
    sc -= min(25.0, 100.0 * m.get("copy_frac", 0.0))
    sc -= min(15.0, m["jumps_per_1000ft"] * 0.5)
    sc -= min(10.0, m["spikes_per_1000ft"] * 0.7)
    sc -= 5.0 if name_guessed else 0.0
    sc -= 0.0 if m["range_ok"] else 20.0
    sc = max(0.0, round(sc, 1))
    if scale_guessed:                     # values not trustworthy: keeps the order inside the group, never above C
        sc = round(sc * 0.55, 1)
    return sc, ("A" if sc >= 80 else "B" if sc >= 60 else "C")


def qc_notes(m: dict, scale_guessed: bool = False, name_guessed: bool = False) -> str:
    out = []
    if scale_guessed: out.append("scale not read from the print (values not trustworthy)")
    if name_guessed: out.append("curve name guessed")
    if m["valid_frac"] < 0.6: out.append("low coverage")
    if (m["longest_gap_ft"] or 0) > 100: out.append("long gap")
    if m.get("copy_frac", 0) > 0: out.append(f"follows {m['copy_partner']} in {100 * m['copy_frac']:.0f}% (one of them mis-traced?)")
    if m.get("n_excursions", 0) >= 1: out.append(f"{m['n_excursions']} block(s) on another line?")
    if m["big_jumps_per_1000ft"] >= 1.5: out.append("big level changes (maybe two curves mixed)")
    elif m["jumps_per_1000ft"] > 25: out.append("many level jumps")
    if m["spikes_per_1000ft"] > 10: out.append("many spikes")
    if not m["range_ok"]: out.append("value range odd")
    return "; ".join(out)


def check_spots(depth, flags, max_spots: int = 20, merge_ft: float = 5.0) -> list[dict]:
    """Depth stretches worth a look in the editor, from the flags (excursion and copy first, then jumps, then spikes)."""
    depth = np.asarray(depth, float); flags = np.asarray(flags, float)
    rank = {4: 0, 5: 1, 3: 2, 2: 3}
    spots = []
    for f in (4, 5, 3, 2):
        idx = np.flatnonzero(flags == f)
        if not len(idx):
            continue
        br = np.flatnonzero(np.diff(depth[idx]) > merge_ft)
        for a, b in zip(np.r_[0, br + 1], np.r_[br, len(idx) - 1]):
            spots.append(dict(top=round(float(depth[idx[a]]), 1), base=round(float(depth[idx[b]]), 1), flag=f, why=FLAG_TEXT[f]))
    spots.sort(key=lambda s: (rank[s["flag"]], s["top"]))
    return spots[:max_spots]
