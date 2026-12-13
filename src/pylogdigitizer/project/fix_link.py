# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Remembered fixes: the hand fixes made on a traced curve, kept as anchors in the well's .pld file.

Both editors (the browser app and the notebook editor) read and write the same anchors, so a fix made
in one shows up in the other and is applied again when the scan is traced again.

* A clicked anchor is one point anchor with its OWN effect range (ft each side) and method
  ("retrace" = the line is re-traced on the ink through the point, "drag" = the line is pulled
  sideways to the point, fading out over the effect range).
* A drawn stroke is stored as a chain of point anchors (method "drag", every spacing_ft along it).
* A wrap mark is a depth range on the backup scale (side "left" / "right"); a void is a depth range
  with no curve.

Anchors are stored per well-level curve name and by depth, so they do not depend on the section or
on the pixel size of a scan. ``scan_px`` keeps the scan position for audit.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .store import DEFAULT_SETTINGS, ProjectStore

MARK_KIND = {"wrapped_right": ("wrap", "right"), "wrapped_left": ("wrap", "left"), "no_curve": ("void", None)}


# ---------------------------------------------------------------------------- value <-> panel x
def _is_log(scale: dict) -> bool:
    return str(scale.get("type", "linear")).startswith("log")


def panel_to_value(scale: dict, width: float, x):
    """Curve value of a panel column (0 = left track edge, width = right edge) on the main scale."""
    l, r = float(scale["left"]), float(scale["right"]); f = np.asarray(x, float) / float(width)
    if _is_log(scale):
        return 10 ** (np.log10(l) + f * (np.log10(r) - np.log10(l)))
    return l + f * (r - l)


def value_to_panel(scale: dict, width: float, v):
    l, r = float(scale["left"]), float(scale["right"]); v = np.asarray(v, float)
    if _is_log(scale):
        with np.errstate(invalid="ignore", divide="ignore"):
            return (np.log10(v) - np.log10(l)) / (np.log10(r) - np.log10(l)) * float(width)
    return (v - l) / (r - l) * float(width)


# ---------------------------------------------------------------------------- session -> anchors
def fix_settings(s) -> dict:
    """Per-fix settings the tracing session does not keep itself (stroke spacing, drag effect), by key."""
    if not hasattr(s, "fix_settings"):
        s.fix_settings = {}
    return s.fix_settings


def stroke_key(st) -> float:
    return round(float(st[0][0]), 1)


def session_fixes(s) -> list[dict]:
    """Every hand fix of one tracing session as anchor dicts (kind, depth_ft, value, depth_end_ft, scan_px, settings)."""
    if s.dm is None or s.T is None:
        return []
    W, sc, out = float(s.width), s.scale, []
    dep = lambda r: round(float(s.dm(float(r))), 3)
    for r, x in s.anchors:
        eff = float(s.anchor_window_ft.get((r, x), DEFAULT_SETTINGS["effect_ft"]))
        out.append(dict(kind="point", depth_ft=dep(r), value=float(panel_to_value(sc, W, x)),
                        scan_px=(float(r), float(s.panel_to_sheet(r, x))), settings=dict(effect_ft=eff, method="retrace")))
    fs = fix_settings(s)
    for st in s.strokes:
        meta = fs.get(stroke_key(st), {})
        if meta.get("method") == "drag" and meta.get("point"):          # a single "drag" anchor (kept as a short stroke)
            r, x = meta["point"]
            out.append(dict(kind="point", depth_ft=dep(r), value=float(panel_to_value(sc, W, x)),
                            scan_px=(float(r), float(s.panel_to_sheet(r, x))),
                            settings=dict(effect_ft=float(meta["effect_ft"]), method="drag")))
            continue
        sp = float(meta.get("spacing_ft", DEFAULT_SETTINGS["spacing_ft"]))
        rr = np.array([p[0] for p in st], float); xx = np.array([p[1] for p in st], float)
        o = np.argsort(rr); rr, xx = rr[o], xx[o]
        dd = np.array([s.dm(float(r)) for r in rr], float)
        want = np.r_[np.arange(dd[0], dd[-1], sp), dd[-1]] if dd[-1] > dd[0] else dd[:1]
        chain = f"{dd[0]:.2f}"
        for d in want:
            r = float(np.interp(d, dd, rr)); x = float(np.interp(d, dd, xx))
            out.append(dict(kind="point", depth_ft=round(float(d), 3), value=float(panel_to_value(sc, W, x)),
                            scan_px=(r, float(s.panel_to_sheet(r, x))),
                            settings=dict(effect_ft=sp, method="drag", spacing_ft=sp, chain=chain)))
    for a, b, k in s.marks:
        kind, side = MARK_KIND.get(k, ("void", None))
        st = dict(side=side) if side else {}
        out.append(dict(kind=kind, depth_ft=dep(min(a, b)), depth_end_ft=dep(max(a, b)), value=None,
                        scan_px=(float(min(a, b)), None), settings=st))
    return out


def _key(kind, depth, end, st) -> tuple:
    st = {**DEFAULT_SETTINGS, **st}                    # the store fills missing settings from the defaults
    return (kind, round(float(depth), 2), None if end is None else round(float(end), 2), st.get("method"),
            round(float(st.get("effect_ft") or 0), 2), st.get("side"), st.get("chain"))


def not_in_session(anchors, fixes: list[dict]) -> list:
    """Stored anchors that the session does not have yet (to put back on a fresh trace)."""
    have = {_key(f["kind"], f["depth_ft"], f.get("depth_end_ft"), f["settings"]) for f in fixes}
    return [a for a in anchors if _key(a.kind, a.depth_ft, a.depth_end_ft, a.settings) not in have]


def sync_store(store: ProjectStore, curve: str, fixes: list[dict], depth_range: tuple[float, float] | None = None) -> dict:
    """Make the stored anchors of one curve (inside depth_range) match the fixes: only the anchors that
    changed are added or deleted, so every other anchor keeps its own id and settings."""
    have = store.list_anchors(curve, depth_range=depth_range)
    want = {}
    for f in fixes:
        want.setdefault(_key(f["kind"], f["depth_ft"], f.get("depth_end_ft"), f["settings"]), f)
    seen, drop = set(), []
    for a in have:
        k = _key(a.kind, a.depth_ft, a.depth_end_ft, a.settings)
        if k in want and k not in seen:
            seen.add(k)
        else:
            drop.append(a.id)
    add = [f for k, f in want.items() if k not in seen]
    if not drop and not add:
        return dict(added=0, deleted=0)
    with store.group("editor fixes"):                 # one undo step in the .pld
        if drop:
            store.delete_anchors(drop)
        for f in add:
            store.add_anchor(curve, f["depth_ft"], f.get("value"), kind=f["kind"], depth_end_ft=f.get("depth_end_ft"),
                             scan_px=f.get("scan_px"), **f["settings"])
    return dict(added=len(add), deleted=len(drop))


# ---------------------------------------------------------------------------- anchors -> session
def drag_stroke(s, row: float, xp: float, effect_ft: float) -> list[tuple[float, float]]:
    """The line near (row, panel x) pulled sideways to the point, fading out over effect_ft each side (drag method)."""
    T = s.T; rows = np.asarray(T["rows"], float); x = np.asarray(T["x"], float)
    ppf = s.dm.px_per_ft if s.dm is not None else 10.0
    half = max(float(effect_ft) * ppf, 2.5 * float(T["fy"]))
    ok = np.isfinite(x)
    m = (rows >= row - half) & (rows <= row + half) & ok
    if m.sum() < 2 or ok.sum() < 2:
        return [(row - T["fy"], xp), (row + T["fy"], xp)]
    dx = xp - float(np.interp(row, rows[ok], x[ok]))
    w = np.clip(1.0 - np.abs(rows[m] - row) / half, 0.0, 1.0)
    return [(float(r), float(v + dx * k)) for r, v, k in zip(rows[m], x[m], w)]


def add_drag(s, row: float, xp: float, effect_ft: float):
    """Drag-method anchor in the tracing session: a short stroke, remembered as one point anchor."""
    pts = drag_stroke(s, row, xp, effect_ft)
    out = s.add_stroke(pts, panel_x=True)
    st = s.strokes[-1]
    fix_settings(s)[stroke_key(st)] = dict(method="drag", effect_ft=float(effect_ft), point=[float(row), float(xp)])
    return out


def apply_to_session(s, anchors, row_of=None) -> int:
    """Put stored anchors (inside this session's depth range) back on a traced session. Returns how many were used."""
    if s.dm is None:
        return 0
    if s.T is None:
        s.auto_trace()
    row_of = row_of or (lambda d: float(s.dm.inverse(d)))
    W, sc = float(s.width), s.scale
    rows = np.asarray(s.T["rows"], float); r0, r1 = float(rows.min()), float(rows.max())
    inside = lambda r: r0 <= r <= r1
    chains: dict[str, list] = {}
    n = 0
    for a in sorted(anchors, key=lambda a: a.depth_ft):
        st = a.settings or {}
        if a.kind in ("wrap", "void"):
            ra, rb = sorted((row_of(a.depth_ft), row_of(a.depth_end_ft)))
            if rb < r0 or ra > r1:
                continue
            kind = "no_curve" if a.kind == "void" else f"wrapped_{st.get('side', 'right')}"
            s.mark_rows(max(ra, r0), min(rb, r1), kind); n += 1
            continue
        r = row_of(a.depth_ft)
        if not inside(r) or a.value is None:
            continue
        xp = float(value_to_panel(sc, W, a.value))
        if not np.isfinite(xp):
            continue
        if st.get("chain"):
            chains.setdefault(st["chain"], []).append((r, xp, st)); continue
        if st.get("method") == "drag":
            add_drag(s, r, xp, float(st.get("effect_ft", DEFAULT_SETTINGS["effect_ft"])))
        else:
            s.add_anchor(r, xp, snap=False, window_ft=float(st.get("effect_ft", DEFAULT_SETTINGS["effect_ft"])), panel_x=True)
        n += 1
    for pts in chains.values():
        if len(pts) < 2:
            r, xp, st = pts[0]; add_drag(s, r, xp, float(st.get("effect_ft", 1.0))); n += 1; continue
        s.add_stroke([(r, xp) for r, xp, _ in pts], panel_x=True)
        fix_settings(s)[stroke_key(s.strokes[-1])] = dict(method="drag", spacing_ft=float(pts[0][2].get("spacing_ft", 1.0)))
        n += len(pts)
    return n


# ---------------------------------------------------------------------------- old hand corrections
def import_manual_json(store: ProjectStore, folder, scan_stem: str | None = None) -> dict:
    """Convert hand corrections saved as <stem>.<curve>.manual.json next to <stem>.trace.npz / .trace.json
    (dots = row, panel x, window ft, spacing ft, method 0 = re-trace / 1 = drag) into anchors.
    The depth of a dot comes from the saved trace rows and depths, its value from the saved x = a*value + b fit
    (log10 value on a log scale). Files already imported are skipped. Returns counts."""
    folder = Path(folder); done = set(store.get_meta("imported_manual", []) or []); n_files = n_anchors = 0; skipped = []
    for p in sorted(folder.glob("*.manual.json")):
        if p.name in done:
            continue
        stem, curve = p.name[:-len(".manual.json")].rsplit(".", 1)
        if scan_stem and not stem.startswith(scan_stem):
            continue
        tj, tz = folder / f"{stem}.trace.json", folder / f"{stem}.trace.npz"
        if not (tj.exists() and tz.exists()):
            skipped.append(f"{p.name}: no saved trace next to it"); continue
        meta = json.loads(tj.read_text(encoding="utf-8")); names = [m["name"] for m in meta]
        if curve not in names:
            skipped.append(f"{p.name}: curve {curve} not in the saved trace"); continue
        i = names.index(curve); z = np.load(tz); m = meta[i]
        rr, dd, fit = np.asarray(z[f"r{i}"], float), np.asarray(z[f"d{i}"], float), np.asarray(z[f"fit{i}"], float)
        ok = np.isfinite(rr) & np.isfinite(dd)
        if ok.sum() < 2 or not np.all(np.isfinite(fit)) or fit[0] == 0:
            skipped.append(f"{p.name}: the saved trace has no depth or scale fit"); continue
        log = str(m.get("type", "linear")).startswith("log")
        dots = json.loads(p.read_text(encoding="utf-8")).get("dots", [])
        with store.batch():
            for q in dots:
                d = float(np.interp(q["row"], rr[ok], dd[ok])); v = (float(q["x"]) - fit[1]) / fit[0]
                v = float(10 ** v) if log else float(v)
                store.add_anchor(curve, d, v, scan_px=(float(q["row"]), None), effect_ft=float(q["window_ft"]),
                                 spacing_ft=float(q["spacing_ft"]), method="drag" if int(q["method"]) == 1 else "retrace")
                n_anchors += 1
            done.add(p.name); store.put_meta("imported_manual", sorted(done))
        n_files += 1
    return dict(files=n_files, anchors=n_anchors, skipped=skipped)


# ---------------------------------------------------------------------------- old notebook-editor state
OLD_SESSION_KEYS = ("calibration", "section", "trace_kw", "x_range", "rows_window", "cost_mode", "auto_layout")


def import_old_state(store: ProjectStore, folder, scan_stem: str | None = None) -> dict:
    """Convert the user state an older notebook editor left next to its traces into the project file:
    the per-curve trace settings of <stem>.<curve>.session.json (meta "old_settings"), and from <stem>.status.json
    the hand-edited curves ("manual", meta "old_manual") and the review flags (scale guessed / name taken from the
    header order, meta "old_review"; shown as QC warnings). Traces and exports are recomputed, so they are ignored.
    Files already imported are skipped. Returns counts."""
    folder = Path(folder); done = set(store.get_meta("imported_old", []) or [])
    sets = dict(store.get_meta("old_settings", {}) or {}); man = dict(store.get_meta("old_manual", {}) or {})
    rev = dict(store.get_meta("old_review", {}) or {}); n_set = n_stat = 0; skipped = []
    keep = lambda stem: not scan_stem or stem.startswith(scan_stem)
    for p in sorted(folder.glob("*.session.json")):
        stem, _, curve = p.name[:-len(".session.json")].rpartition(".")
        if p.name in done or not stem or not keep(stem):
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as ex:
            skipped.append(f"{p.name}: {type(ex).__name__}"); continue
        sets.setdefault(stem, {})[d.get("curve") or curve] = {k: d[k] for k in OLD_SESSION_KEYS if k in d}
        done.add(p.name); n_set += 1
    for p in sorted(folder.glob("*.status.json")):
        stem = p.name[:-len(".status.json")]
        if p.name in done or not keep(stem):
            continue
        try:
            st = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as ex:
            skipped.append(f"{p.name}: {type(ex).__name__}"); continue
        if st.get("manual"):
            man[stem] = sorted(set(st["manual"]))
        flags = {}
        for part in (st.get("review") or "").split("; "):       # "GR: scale, name; DT: scale"
            if ":" in part:
                nm, items = part.split(":", 1)
                flags[nm.strip()] = dict(scale="scale" in items, name="name" in items)
        if flags:
            rev[stem] = flags
        done.add(p.name); n_stat += 1
    if n_set or n_stat:
        with store.batch():
            store.put_meta("old_settings", sets); store.put_meta("old_manual", man); store.put_meta("old_review", rev)
            store.put_meta("imported_old", sorted(done))
    return dict(sessions=n_set, status=n_stat, skipped=skipped)


def old_review_flags(store: ProjectStore) -> dict:
    """{curve name: dict(scale=bool, name=bool)} over every imported section (a flag counts when any section has it)."""
    out = {}
    for flags in (store.get_meta("old_review", {}) or {}).values():
        for nm, f in flags.items():
            o = out.setdefault(nm, dict(scale=False, name=False))
            o["scale"] |= bool(f.get("scale")); o["name"] |= bool(f.get("name"))
    return out
