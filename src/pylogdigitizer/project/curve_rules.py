# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Curve and scale rules: which curve is which, and what its printed scale is.

The rules read the header OCR words and the line styles found in each track and PROPOSE a curve map
(curve name, family, track, scale, backup scale, wrap side). Nothing is traced from a proposal: the
curve map must be confirmed once per well before tracing (the rules only pre-fill it).

Also here: the rules applied right after tracing (empty track, samples above / below the log grid).
"""
from __future__ import annotations

import copy
import math
import re

import numpy as np

RULES_VERSION = 1
DEFAULT_FAMILIES = ("GR", "SP", "RES", "DT")
TRACE_UNSURE = True          # the main curve of a track whose type is not known is proposed as family "UNK"

GR_PAT = r"^(GR|GAMMA|GAPI)"
SP_PAT = r"^(SP|SPONT|SELF)"                    # SELF-POTENTIAL on old electric logs
DT_PAT = r"^(DT|DELT|SONIC|BHC|AC$)"
# resistivity: one curve is kept, the deepest reading available (lower rank = deeper)
RES_RANKS = [
    (0, r"^(ILD|RILD|LLD|RLLD|IDPH|RD$|RT|DEEP|RESDEEP|DIL|ID$|ILDC|ILD\d)"),          # deep induction / laterolog
    (1, r"^(64|R64|LN|LONG|LAT|RES$|RES\d|RESIST|R$|R\d|NORM|ES$|IND)"),                # long normal, lateral, generic
    (2, r"^(ILM|RILM|LLM|IMPH|MED|28|IM$)"),                                           # medium
    (3, r"^(SFL|MSFL|LLS|RLLS|SN|16|R16|RXO|SHALLOW|MICRO|MINV|MNOR|LL)"),             # shallow / flushed zone
]
NOT_RES = r"^(CIL|CILD|CILM|COND|CIM|SIG|MMHO)"                                       # conductivity, not resistivity
KW = dict(SP=r"SPONT|POTENTIAL|MILLIVOLT|SELF.?POT",
          GR=r"GAMMA|\bAPI\b|GAPI",
          RES=r"RESIST|\bOHM|OHMS|NORMAL|LATERAL|LATEROLOG|GUARD|\bILD\b|\bSFL\b|\bLLD\b|\bLL\d|\bRT\b",
          COND=r"CONDUCT|\bM\s?MHO|MMHO|MILLIMHO|MHOS",
          DT=r"SONIC|INTERVAL.?TRANSIT|TRANSIT.?TIME|MICRO.?SEC|\bUSEC|\bDT\b",
          OTHER=r"CALIPER|NEUTRON|DENSITY|POROSITY|MICROLOG|TEMPERATURE|TENSION|COLLAR")
UNIT_FAMILY = [(r"^M\s?V", "SP"), (r"^G?API", "GR"), (r"^OHM", "RES"), (r"MHO", "COND"), (r"^U?S/?F|USEC|MICROSEC", "DT")]
DISCLAIMER = r"GUA.?RANT|ACCURACY|INTERPRE|LIAB|RESPON|NEGLIG|AGREE|NEITHER|WARRANT|CORRECTNESS|DAMAGE|EMPLOY|SERVANT|CONDITIONS"
SP_SCALE_MARK = r"^[-−–]+[|lI1]?[0-9O]{1,2}[|lI1]?\+$"   # "-|10|+" (mV per division); OCR often reads "-1101+"
NOT_RUN = dict(GR=r"(GAMMA|\bGR\b|\bMA)\W{0,3}(RAY\W{0,3})?NOT\W{0,3}RUN", SP=r"(\bSP\b|POTENTIAL)\W{0,3}NOT\W{0,3}RUN")

EMPTY_GRID_FRAC = 0.5       # a trace with more than this share on vertical grid lines ...
EMPTY_SPREAD_PX = 4.0       # ... or a straight trace (5-95 % x spread below this) = empty track
EMPTY_SPREAD_FRAC = 0.08    # ... or a trace along a track border (spread below this share of the width, within 10 % of a border)
GRID_CUT_MAX_FRAC = 0.30    # a grid cut that would remove more than this share of the traced samples is not applied


# ---------------------------------------------------------------------------- names and families
def res_rank(name: str):
    n = (name or "").strip().upper().replace(" ", "").replace(".", "")
    if not n or re.match(NOT_RES, n):
        return None
    for rank, pat in RES_RANKS:
        if re.match(pat, n):
            return rank
    return None


def family_of(name: str):
    """GR / SP / DT / RES from a curve name, else None."""
    n = (name or "").strip().upper().replace(" ", "")
    for fam, pat in (("GR", GR_PAT), ("SP", SP_PAT), ("DT", DT_PAT)):
        if re.match(pat, n):
            return fam
    return "RES" if res_rank(name) is not None else None


def mnemonic(name: str) -> str:
    return re.sub(r"[^A-Z0-9_]", "_", (name or "CURVE").upper())[:12] or "CURVE"


def kw_families(text: str) -> set:
    t = (text or "").upper()
    return {f for f, p in KW.items() if re.search(p, t)}


def junk_label(label: str) -> bool:
    """a header 'curve row' that is really disclaimer or remarks text"""
    t = (label or "").upper()
    if re.search(DISCLAIMER, t):
        return True
    return len(t.split()) >= 7 and not kw_families(t)


def clean_header(H: dict | None, notes: list) -> dict | None:
    """Drop header curve rows that are disclaimer text (they would shift the names of the real curves)."""
    if not H or not H.get("curves"):
        return H
    keep = [c for c in H["curves"] if not junk_label(c.get("label", ""))]
    if len(keep) < len(H["curves"]):
        notes.append(f"header: {len(H['curves']) - len(keep)} disclaimer rows ignored")
        H = dict(H, curves=keep)
    return H


def good_rows(H) -> int:
    """header curve rows that look real: not disclaimer text, and a curve word or a known curve name"""
    n = 0
    for c in (H or {}).get("curves") or []:
        lab = c.get("label", "")
        if junk_label(lab):
            continue
        mn = (((c.get("mnemonic") or {}).get("value")) or "").upper()
        if kw_families(lab) or (mn and mn != "RES" and mn in re.findall(r"[A-Z0-9]+", lab.upper()) and family_of(mn)):
            n += 1
    return n


# ---------------------------------------------------------------------------- log grid rows
def grid_lines(ink, x0, x1, frac=0.6):
    """centre rows of the horizontal lines that cross a track"""
    g = np.flatnonzero(np.asarray(ink[:, int(x0):int(x1)]).mean(axis=1) >= frac)
    if not len(g):
        return np.array([])
    br = np.flatnonzero(np.diff(g) > 2)
    return np.array([g[a:b + 1].mean() for a, b in zip(np.r_[0, br + 1], np.r_[br, len(g) - 1])])


def grid_top(ink, x0, x1) -> float | None:
    """First row of the regular log grid in a track. Walks up from inside the log body along evenly spaced
    horizontal lines and stops at the first uneven gap: header tables have lines too, but not evenly spaced."""
    ln = grid_lines(ink, x0, x1)
    if len(ln) < 8:
        return None
    med = float(np.median(np.diff(ln)[len(ln) // 2:]))
    i = min(int(np.searchsorted(ln, np.quantile(ln, 0.6))), len(ln) - 1)

    def up(i, qmax):
        for j in range(i - 1, -1, -1):
            q = (ln[i] - ln[j]) / med
            if q > qmax:
                return None
            if round(q) >= 1 and abs(q - round(q)) < 0.12:
                return j
        return None

    def regular_from(j, n=6):
        for _ in range(n):
            j = up(j, 3.2)
            if j is None:
                return False
        return True

    while True:
        nxt = up(i, 3.2)
        if nxt is None:             # a blank band inside the log: the grid goes on above it if it is regular there
            nxt = up(i, 15)
            if nxt is None or not regular_from(nxt):
                return float(ln[i])
        i = nxt


def grid_end(ink, x0, x1) -> float | None:
    """last row where a grid line crosses the track"""
    g = np.flatnonzero(np.asarray(ink[:, int(x0):int(x1)]).mean(axis=1) >= 0.6)
    return float(g[-1]) if len(g) else None


# ---------------------------------------------------------------------------- header and scales
HEADER_ALWAYS_ROWS = 1100   # header OCR always probes the first rows of a section ...
HEADER_EMPTY_STOP = 3       # ... and below them stops after this many probes in a row that read no curve rows


def header_probes(L) -> list[int]:
    """Probe rows for the header OCR: every 140 rows from row 60 down to row 1100, or to just below the top of
    the log grid when the grid starts lower (the scale table sits above the grid)."""
    n_rows = L.ink.shape[0]
    tops = []
    try:
        ink = np.asarray(L.ink) > 0
        tops = [t for t in (grid_top(ink, tr["left"], tr["right"]) for tr in L.tracks if tr.get("kind") == "track") if t is not None]
    except Exception:
        pass
    limit = max([HEADER_ALWAYS_ROWS] + [t + 100 for t in tops])
    return list(range(60, max(61, min(int(limit), n_rows - 200)), 140))


def read_header(image, L, notes: list | None = None):
    """Header OCR at the probe rows (header_probes). The probe with the most real curve rows wins; probing stops
    at the first probe with a real curve row. Below the first HEADER_ALWAYS_ROWS rows it also stops after
    HEADER_EMPTY_STOP probes in a row that read no curve rows at all (no header there). Returns the best
    proposal or None."""
    from pylogdigitizer import header_ocr
    best, best_key, used, empty = None, (-1, -1), None, 0
    for pr in header_probes(L):
        try:
            Lp = copy.copy(L); Lp.probe_row = int(pr)
            H = header_ocr.propose_header(image, layout=Lp)
        except Exception as e:
            if notes is not None:
                notes.append(f"header OCR failed at row {pr}: {type(e).__name__}")
            continue
        key = (good_rows(H), len(H.get("curves") or []))
        if key > best_key:
            best, best_key, used = H, key, pr
        if key[0] >= 1:
            break
        empty = empty + 1 if (pr > HEADER_ALWAYS_ROWS and not H.get("curves")) else 0
        if empty >= HEADER_EMPTY_STOP:
            if notes is not None:
                notes.append(f"no header curve rows in {empty} probes below row {HEADER_ALWAYS_ROWS}: header reading stopped at row {pr}")
            break
    if notes is not None and best is not None and best.get("curves"):
        notes.append(f"header read at row {used}: {len(best['curves'])} curves ({best_key[0]} look real)")
    return best


def fix_scales(curves: list, H: dict | None, notes: list) -> None:
    """Re-read each curve's printed scale from the header words under its name. On these prints the left number
    is left-aligned on the track border and the right number right-aligned on the other border. When two curves
    share a wide track the numbers cover only part of it: the edge values are extrapolated and scale_frac says
    which part of the track the curve lives in. Values come only from the printed scale."""
    if not H:
        return
    rows = H.get("curves") or []
    for c in curves:
        row = next((r for r in rows if r.get("track") == c["track"] and (r.get("mnemonic") or {}).get("value") == c["name"]), None)
        tr = (H.get("tracks") or {}).get(c["track"])
        if row is None or not tr or not tr.get("x"):
            continue
        tx0, tx1 = tr["x"]; tw = float(tx1 - tx0)
        ny = (row.get("evidence") or {}).get("name_y")
        if ny is None or tw <= 0:
            continue
        cand = []                                           # numbers under the curve name: (y centre, value, x0, x1)
        for w in tr.get("words", []):
            txt = str(w.get("text", "")).strip().replace(",", "")
            yc = (w["y0"] + w["y1"]) / 2
            if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", txt) and ny + 5 <= yc <= ny + 140:
                cand.append((yc, float(txt), w["x0"], w["x1"]))
        cand.sort()
        rows_ = []                                          # scale rows (words at nearly the same y), top to bottom
        for it in cand:
            if rows_ and it[0] - rows_[-1][-1][0] < 18:
                rows_[-1].append(it)
            else:
                rows_.append([it])
        if not rows_ or rows_[0][0][0] > ny + 65:
            continue
        use = [rows_[0]]                                    # a second scale row right below that starts at the same value
        for rw in rows_[1:]:
            if rw[0][0] - use[-1][0][0] <= 100 and len(rw) >= 2 and abs(min(rw, key=lambda a: a[2])[1] - min(use[0], key=lambda a: a[2])[1]) < 1e-9:
                use.append(rw)
        pairs, nums = [], []
        for rw in use:
            rw = sorted(((v, x0, x1) for _, v, x0, x1 in rw), key=lambda a: a[1])
            rw = [a for a in rw if not any(b is not a and b[1] <= a[1] + 3 and a[2] <= b[2] + 3 and (b[2] - b[1]) > (a[2] - a[1]) for b in rw)]
            nums += rw
            pairs += [(rw[i], rw[i + 1]) for i in range(0, len(rw) - 1, 2)]
        if len(nums) < 2 or not pairs:
            continue
        nx = next(((w["x0"] + w["x1"]) / 2 for w in tr.get("words", [])
                   if str(w.get("text", "")).upper().startswith(c["name"][:2]) and abs((w["y0"] + w["y1"]) / 2 - ny) < 25), None)
        if nx is None:                                      # the widest of equal-looking scales is the main curve
            pair = max(pairs[:1] + [q for q in pairs[1:] if abs(q[0][1] - pairs[0][0][1]) < 30], key=lambda q: abs(q[1][0] - q[0][0]))
        else:
            pair = min(pairs, key=lambda q: ((0 if q[0][1] <= nx <= q[1][2] else min(abs(nx - q[0][1]), abs(nx - q[1][2]))), -abs(q[1][0] - q[0][0])))
        if len(use) > 1:
            notes.append(f"{c['name']}: {len(use)} printed scales, the widest is used")
        (v0, a0, _), (v1, _, b1) = pair
        fl, fr = (a0 - tx0) / tw, (b1 - tx0) / tw
        fl = 0.0 if fl < 0.10 else fl                       # snap to the usual layouts: whole track or halves
        fr = 1.0 if fr > 0.80 else fr
        fl = 0.5 if abs(fl - 0.5) < 0.08 else fl
        fr = 0.5 if abs(fr - 0.5) < 0.08 else fr
        if fr - fl < 0.2 or v0 == v1:
            continue
        log = c.get("type") == "log"
        if log and min(v0, v1) <= 0:
            c["type"], log = "linear", False
            notes.append(f"{c['name']}: printed scale {v0:g}..{v1:g} starts at 0, so linear (not log)")
        x0, x1 = (math.log10(v0), math.log10(v1)) if log else (v0, v1)
        k = (x1 - x0) / (fr - fl)
        e0, e1 = x0 - k * fl, x0 + k * (1 - fl)
        c["left"], c["right"] = (10 ** e0, 10 ** e1) if log else (e0, e1)
        c["scale_frac"] = [fl, fr] if (fl > 0.02 or fr < 0.98) else None
        c["review"] = [r for r in (c.get("review") or []) if r != "scale"]
        notes.append(f"{c['name']} scale {v0:g}..{v1:g}" + (f" (part of track {fl:.2f}-{fr:.2f})" if c["scale_frac"] else ""))


def _style_left_share(ID: dict, c: dict) -> float | None:
    """share of one line style's ink in the left half of its track (a wide track holds resistivity on the left and
    conductivity on the right)"""
    try:
        k = list(ID["names"]).index(c["cls"])
        x0, x1 = (int(round(v)) for v in ID["tracks"][c["track"]])
        r0, r1 = (int(v) for v in ID["body_rows"])
        xs = np.nonzero(np.asarray(ID["labels"])[r0:r1:4, x0:x1] == k)[1]
        return float((xs < (x1 - x0) / 2).mean()) if len(xs) else None
    except Exception:
        return None


def classify_curves(curves: list, ID: dict, H: dict | None, notes: list, families=DEFAULT_FAMILIES) -> None:
    """Set c['family'] (GR / SP / RES / DT / COND / OTHER / UNK / None) and c['family_from'] (the clue used)."""
    tw = {t: float(r - l) for t, (l, r) in ID["tracks"].items()}
    narrow = min(tw.values()) if len(tw) > 1 else None
    htr = (H or {}).get("tracks") or {}
    all_text = " ".join(str(w.get("text", "")) for t in htr.values() for w in t.get("words", []))
    not_run = {f for f, p in NOT_RUN.items() if re.search(p, all_text.upper())}

    def half(c):            # 'L' / 'R' / 'LR' in a double-wide track, else None
        l, r = ID["tracks"][c["track"]]
        if not (narrow and (r - l) >= 1.8 * narrow):
            return None
        f = _style_left_share(ID, c)
        return None if f is None else ("L" if f >= 0.75 else "R" if f <= 0.25 else "LR")

    def track_words(t, side=None):
        l, r = ID["tracks"][t]; mid = (l + r) / 2
        lines = {}
        for w in (htr.get(t) or {}).get("words", []):
            lines.setdefault(int(round(w["y0"] / 14.0)), []).append(w)
        ws = [w for ln in lines.values() if not junk_label(" ".join(str(x.get("text", "")) for x in ln)) for w in ln]
        if side == "L":
            ws = [w for w in ws if (w["x0"] + w["x1"]) / 2 < mid]
        elif side == "R":
            ws = [w for w in ws if (w["x0"] + w["x1"]) / 2 >= mid]
        return ws

    for c in curves:
        c["half"] = half(c)
        fam, src = None, None
        if not c["name"].startswith("TRACK"):
            kw = kw_families(c.get("header", ""))
            kw = (kw - {"OTHER"}) or kw
            if kw == {"RES", "COND"} and c["half"]:
                fam, src = ("COND" if c["half"] == "R" else "RES"), "header words + half of the wide track"
            elif len(kw) == 1:
                fam, src = next(iter(kw)), "header words"
            if fam is None:
                fam = family_of(c["name"]); src = "name" if fam else None
            if fam is None:
                u = (c.get("unit") or "").upper().replace(" ", "")
                fam = next((f for p, f in UNIT_FAMILY if re.search(p, u)), None); src = "unit" if fam else None
            if fam == "RES" and c["half"] == "R" and "COND" in kw_families(" ".join(w["text"] for w in track_words(c["track"], "R"))):
                fam, src = "COND", "right half of the wide track is conductivity"
        c["family"], c["family_from"] = fam, src

    side_of = lambda c: "L" if c["half"] == "LR" else c["half"]
    for t in sorted({c["track"] for c in curves}):
        for side in sorted({side_of(c) for c in curves if c["track"] == t}, key=str):
            grp = [c for c in curves if c["track"] == t and side_of(c) == side]
            if any(c["family"] in families for c in grp):
                continue
            free = sorted((c for c in grp if c["family"] is None), key=lambda c: -c.get("coverage", 0))
            if not free:
                continue
            ws = track_words(t, side)
            raw = kw_families(" ".join(str(w.get("text", "")) for w in ws))
            if side == "R" and "COND" in raw:
                continue
            kw = raw & set(families)
            if any(re.match(SP_SCALE_MARK, str(w.get("text", "")).strip()) for w in ws):
                kw = (kw | {"SP"}) if "GR" not in kw else kw
            if any(c["family"] in ("COND", "OTHER") for c in grp) and not kw:
                continue
            c = free[0]
            if len(kw) == 1:
                c["family"], c["family_from"] = next(iter(kw)), "words of its track" + (" half" if side else "")
            elif TRACE_UNSURE:
                c["family"], c["family_from"] = "UNK", "unsure: only position (" + (", ".join(sorted(kw)) + " named in the track" if kw else "no name in the header") + ")"
    for c in curves:
        if c["family"] in not_run:
            notes.append(f"{c['name']}: header says {c['family']} was NOT RUN: not traced")
            c["family"], c["family_from"] = None, "header says not run"
        if c["family"] in families and c["name"].startswith("TRACK"):
            c["name"] = c["family"] if not any(o is not c and o["name"] == c["family"] for o in curves) else c["name"]
            c["review"] = sorted(set(c.get("review") or []) | {"name"})


def wrap_side_for(left, right, backup) -> str | None:
    """Edge the curve leaves through when it goes past its scale onto the backup scale: 'right' when the backup
    continues from the right value (GR 0-150, backup 150-300), else 'left' (DT 140-40, backup 240-140)."""
    if backup is None:
        return None
    bl, br = backup
    return "right" if abs(bl - right) <= abs(br - left) else "left"


def propose_curves(image, rows=None, layout=None, families=DEFAULT_FAMILIES, header=None, read_header_ocr: bool = True,
                   section: str | None = None) -> dict:
    """Curve map proposal for one section: dict(curves=[entry, ...], notes=[...], header_names=[...], families=[...]).
    Each entry has name, family, family_from, track, left, right, scale_type, backup, wrap_side, unit,
    scale_frac, review (what was guessed), line_style, coverage and section."""
    from pylogdigitizer import curve_identify as ci
    from pylogdigitizer import workflows as wf
    from pylogdigitizer.scan_io import is_color_scan, load_rgb
    notes: list = []
    L = layout or wf.analyze_layout(image, rows=rows)
    H = header
    if H is None and read_header_ocr:
        H = read_header(image, L, notes)
    H = clean_header(H, notes)
    rgb = load_rgb(image) if (rows is None and is_color_scan(image)) else None
    ID = ci.identify_curves(image, L, H, rgb=rgb)
    have = {c["track"] for c in ID["curves"]}
    miss = [h["track"] for h in (H or {}).get("curves") or []
            if h["track"] not in have and family_of(((h.get("mnemonic") or {}).get("value")) or "") in families]
    if miss:                                    # the header names a wanted curve but no line style was found: fainter lines
        ID2 = ci.identify_curves(image, L, H, rgb=rgb, min_coverage=0.15)
        if {c["track"] for c in ID2["curves"]} >= set(miss) | have:
            ID = ID2
            notes.append(f"line style found with lower coverage in {','.join(sorted(set(miss)))}")
    curves = [dict(c) for c in ID["curves"]]
    header_names = [((c.get("mnemonic") or {}).get("value") or "") for c in (H or {}).get("curves") or []]
    if not curves:
        return dict(curves=[], notes=notes + ["no curves identified"], header_names=header_names, families=[])
    for c in curves:
        c["review"] = list(c.get("review") or [])
    fix_scales(curves, H, notes)
    classify_curves(curves, ID, H, notes, families)
    res_c = sorted((c for c in curves if c["family"] == "RES"),
                   key=lambda c: (res_rank(c["name"]) if res_rank(c["name"]) is not None else 1.5, -c.get("coverage", 0)))
    for c in res_c[1:]:                         # keep only the deepest resistivity
        c["family"] = None
    if len(res_c) > 1:
        notes.append(f"RES = {res_c[0]['name']} (deepest of {[c['name'] for c in res_c]})")
    want = set(families) | {"UNK"}
    keep = [c for c in curves if c["family"] in want]
    named = {c["track"] for c in keep if not c["name"].startswith("TRACK")}
    keep = [c for c in keep if not (c["name"].startswith("TRACK") and c["track"] in named and c["family"] == "UNK")]
    out, used = [], set()
    for c in keep:
        name = mnemonic(c["name"])
        if name in used:                        # two tracks with the same name: keep both, the second gets a suffix
            k = 2
            while f"{name}_{k}" in used:
                k += 1
            name = f"{name}_{k}"; c["review"] = sorted(set(c["review"]) | {"name"})
            notes.append(f"{c['name']} in {c['track']}: name already used, proposed as {name}")
        used.add(name)
        left, right, stype = c.get("left"), c.get("right"), c.get("type") or "linear"
        if left is None or right is None or (stype == "log" and min(left, right) <= 0):
            left, right = (1.0, 100.0) if stype == "log" else (0.0, 100.0)
            c["review"] = sorted(set(c["review"]) | {"scale"})
        frac = c.get("scale_frac")
        if frac is None and c.get("half") in ("L", "R") and c["family"] in ("RES", "UNK", "SP", "GR", "DT"):
            frac = [0.0, 0.5] if (c["half"] == "L" or c["family"] == "RES") else [0.5, 1.0]
        backup = list(c["backup"]) if c.get("backup") is not None else None
        out.append(dict(name=name, header_name=c["name"], family=c["family"], family_from=c.get("family_from"),
                        track=c["track"], left=float(left), right=float(right), scale_type=stype, backup=backup,
                        wrap_side=wrap_side_for(left, right, backup), unit=c.get("unit") or "", scale_frac=frac,
                        review=sorted(c["review"]), line_style=c.get("cls"), coverage=round(float(c.get("coverage") or 0), 3),
                        section=section))
    fams = sorted({e["family"] for e in out if e["family"] != "UNK"})
    return dict(curves=out, notes=notes, header_names=header_names, families=fams)


# ---------------------------------------------------------------------------- after tracing
def empty_track(panel, x) -> dict:
    """An empty track (curve not run, only the grid) gives a trace on the vertical grid lines, a straight trace,
    or one along a track border. Works in the track panel (columns = panel x)."""
    x = np.asarray(x, float); fin = np.isfinite(x)
    pan = np.asarray(panel) > 0
    W = pan.shape[1]
    if fin.sum() < 20:
        return dict(empty=True, on_grid=1.0, spread=0.0, at_edge=False)
    cols = np.flatnonzero(pan[::3].mean(axis=0) >= 0.5)
    X = x[fin]
    on = float((np.abs(X[:, None] - cols[None, :]).min(axis=1) <= 3).mean()) if len(cols) else 0.0
    spread = float(np.percentile(X, 95) - np.percentile(X, 5)); med = float(np.median(X))
    at_edge = spread < EMPTY_SPREAD_FRAC * W and min(med, W - med) < 0.1 * W
    return dict(empty=bool(on > EMPTY_GRID_FRAC or spread < EMPTY_SPREAD_PX or at_edge), on_grid=round(on, 2),
                spread=round(spread, 1), at_edge=bool(at_edge))


def grid_cut(panel, panel_rows, value, label_rows=None) -> tuple[np.ndarray, str]:
    """Nothing is traced outside the log grid: samples above the first regular grid line (header tables) and below
    the last grid line are emptied. The grid is looked for in this section's panel only. A cut that would remove
    more than GRID_CUT_MAX_FRAC of the traced samples is not applied (the grid was probably misread)."""
    pan = np.asarray(panel) > 0; v = np.asarray(value, float).copy(); r = np.asarray(panel_rows, float)
    W = pan.shape[1]
    top, end = grid_top(pan, 0, W), grid_end(pan, 0, W)
    lab = np.sort(np.asarray(label_rows, float)) if label_rows is not None and len(label_rows) >= 2 else None
    if lab is not None:               # the printed grid cannot start / end far from the depth labels: such a cut is not trusted
        sp = float(np.median(np.diff(lab)))
        if top is not None and top > lab[0] + 2 * sp:
            top = None
        if end is not None and end < lab[-1] - 2 * sp:
            end = None
    cut = np.zeros(len(v), bool)
    if top is not None:
        cut |= r < top + 5
    if end is not None:
        cut |= r > end - 10
    n = int((cut & np.isfinite(v)).sum()); tot = int(np.isfinite(v).sum())
    if n == 0:
        return v, ""
    if tot and n > GRID_CUT_MAX_FRAC * tot:
        return v, f"grid cut not applied (would remove {n} of {tot} samples)"
    v[cut] = np.nan
    return v, f"{n} samples outside the log grid removed"
