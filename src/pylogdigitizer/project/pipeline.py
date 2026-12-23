# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Project mode: a staged, resumable pipeline for one well, saved in its ``<well>.pld`` project.

Stages (each reads and writes the project, skips work that is already done, and reports "n / N (xx%)"):
  A     Prepare     find the log sections on each scan (title pages, remarks and blank tail skipped) and
                    measure the straighten transform of each section (stored, the image is not copied)
  A2    Triage      tracks, depth labels and depth range of each section; header scale proposals for review
  B     Trace       trace every curve of the confirmed curve map in every selected section
  C     Export      apply the hand fixes (anchors), put each curve on the depth grid, fill gaps per the fill level
  D     Merge       join the sections into one curve set per well and write the well LAS (with source flags)
  QC    Check       coverage, longest gap and sudden steps per curve; a score that orders the review queue
  edit  Review      the curves waiting for a look in the editor, worst QC score first

The curve and scale rules (curve_rules) only PROPOSE the curve map in A2; it must be confirmed once per
well (confirm_curve_map) before B traces. The default tracer is the hybrid trace (hybrid_trace); gaps are filled
per the fill level (gap_fill) and hand anchors are re-traced on the grid-removed track image (apply_fixes).
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import traceback
from pathlib import Path
from typing import Callable

import numpy as np

from pylogdigitizer.project import curve_rules as cr
from pylogdigitizer.project import gap_fill as gf
from pylogdigitizer.project import qc_rules as qr
from pylogdigitizer.project.store import ProjectStore, open_project

STAGES = ("A", "A2", "B", "C", "D", "QC", "edit")
STAGE_TITLES = {"A": "Prepare sections", "A2": "Triage sections", "B": "Trace curves", "C": "Export curves",
                "D": "Merge well", "QC": "Quality check", "edit": "Review queue"}
FILL_LEVELS = ("traced", "retraced", "estimated")   # confident trace only / + image re-trace of gaps / + estimated values
SOURCE_TRACED, SOURCE_RETRACED, SOURCE_ESTIMATED = 0, 1, 2

DEFAULT_SETTINGS = dict(
    find_sections=True,       # A: look for log sections on long strips (else the whole scan is one section)
    straighten="auto",        # A: "auto" (straighten when the grid is bent), "off"
    use_ocr=True,             # A2 / B: read depth labels with OCR
    text_bridge=True,         # B: the first trace joins the curve across text printed or written on it (OCR boxes)
    depth_window=None,        # A2: [top, bottom] ft; only the sections that best cover it are traced
    max_sections=2,           # A2: at most this many sections per depth window (the second only when it adds depth)
    families=list(cr.DEFAULT_FAMILIES),   # A2: curve families to propose (plus "UNK" for an unnamed main curve)
    read_header=True,         # A2: read the header with OCR and propose the curve map
    trace_method="hybrid",    # B: "hybrid" (default, hybrid_trace) or "conventional" (the 0.5.0 tracer)
    step_ft=0.5,              # C / D: depth step of the exported curves
    fill="retraced",          # C: one of FILL_LEVELS
    max_gap_ft=20.0,          # C: longest gap that may be filled
    out_dir=None,             # D: folder for the well LAS (default: next to the project file)
)


# ---------------------------------------------------------------------------- progress
class Progress:
    """Calls ``report(stage, n, N, text)``; the default prints 'B  Trace curves  3 / 8 (38%)  s1/GR'."""

    def __init__(self, report: Callable | None = None):
        self.report = report or self._print

    @staticmethod
    def _print(stage, n, N, text=""):
        pct = 100.0 * n / N if N else 100.0
        print(f"{stage:<4} {STAGE_TITLES.get(stage, stage):<17} {n} / {N} ({pct:.0f}%)  {text}", flush=True)

    def __call__(self, stage, n, N, text=""):
        self.report(stage, n, N, text)


def progress_text(n: int, N: int) -> str:
    return f"{n} / {N} ({(100.0 * n / N if N else 100.0):.0f}%)"


def _sig(*parts) -> str:
    return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------- stage A helpers
def find_log_runs(ink: np.ndarray, band: int = 50, min_lines: int = 5, min_rows: int = 2500, max_gap: int = 50) -> list:
    """Row ranges of a scan where log tracks are: a band of rows counts as log when it holds at least
    ``min_lines`` persistent vertical lines (track borders). Returns [(row0, row1), ...] top to bottom."""
    H = ink.shape[0]
    flags = []
    for b0 in range(0, H - band + 1, band):
        cs = ink[b0:b0 + band].sum(axis=0)
        p = np.pad(cs, 2, mode="edge")
        cs = np.max([p[i:i + len(cs)] for i in range(5)], axis=0)     # tolerate a few px of tilt
        hit = np.flatnonzero(cs >= 0.6 * band)
        n = int((np.diff(hit) > 12).sum() + 1) if len(hit) else 0
        flags.append(n >= min_lines)
    flags = np.array(flags, bool)
    runs, i = [], 0
    while i < len(flags):
        if flags[i]:
            j = i
            while j < len(flags) and (flags[j] or flags[j:j + max_gap // band + 1].any()):
                j += 1
            while j > i and not flags[j - 1]:
                j -= 1
            if (j - i) * band >= min_rows:
                runs.append((i * band, min(H, j * band)))
            i = max(j, i + 1)
        else:
            i += 1
    return runs


def section_image(store: ProjectStore, sid: str) -> tuple[Path, tuple[int, int] | None]:
    """(image path, rows) to digitize a section: the scan and the section rows, or the straightened
    section rebuilt from the scan and the stored transform (kept in the deletable cache folder)."""
    s = store.section(sid)
    if not s["info"].get("straightened"):
        return Path(s["scan"]), (s["row0"], s["row1"])
    out = store.cache_dir / f"{sid}_straight.tif"
    if not out.exists():
        from PIL import Image
        from pylogdigitizer import straighten as sg
        from pylogdigitizer.grid_rectify import Lattice
        from pylogdigitizer.scan_io import load_ink, copy_dpi
        ink = load_ink(s["scan"])[s["row0"]:s["row1"]]
        g = lambda k: store.get_array(f"A/{sid}/lattice_{k}")
        lat = Lattice(g("X"), g("Y"), g("u"), g("v"), tuple(s["info"]["lattice_shape"]))
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(~sg.warp(ink, lat)).convert("1").save(out, compression="group4", **copy_dpi(s["scan"]))
    return out, None


# ---------------------------------------------------------------------------- tracers and fillers (hooks)
def trace_conventional(image: Path, rows, entry: dict, settings: dict) -> dict:
    """0.5.0 tracer through workflows.digitize_curve. Returns dict(depth, value)."""
    from pylogdigitizer import workflows as wf
    kw = dict(entry.get("trace") or {})
    for k in ("first_depth", "width", "wrap_side", "scale_type", "label_interval"):
        if entry.get(k) is not None:
            kw[k] = entry[k]
    if entry.get("backup") is not None:
        kw["backup"] = tuple(entry["backup"])
    if entry.get("depth_range") is not None:
        kw["depth_range"] = tuple(entry["depth_range"])
    R = wf.digitize_curve(image, entry["track"], (entry["left"], entry["right"]), rows=rows,
                          use_ocr=settings.get("use_ocr", True), **kw)
    T = R["trace"]
    return dict(depth=np.asarray(R["depth"], float), value=np.asarray(R["value"], float), panel=R["panel"],
                x=np.asarray(T["x"], float), panel_rows=np.asarray(T["rows"], float) - R["panel_rows"][0])


def panel_path(store: ProjectStore, key: str) -> Path:
    return store.cache_dir / ("panel_" + key.replace("/", "__") + ".png")


def save_panel(store: ProjectStore, key: str, panel) -> None:
    """The track image a curve was traced on, in the deletable cache folder (shown by the notebook editor)."""
    try:
        from PIL import Image
        p = panel_path(store, key); p.parent.mkdir(parents=True, exist_ok=True)
        a = np.asarray(panel)
        img = (a > 0) if a.dtype == bool or a.max() <= 1 else (a < 128)
        Image.fromarray(~img).convert("1").save(p, optimize=True)
    except Exception:
        pass


def _frac_scale(left: float, right: float, stype: str, frac) -> tuple[float, float]:
    """Scale values at the edges of a part of the track (frac = [lo, hi] share of the track width)."""
    lg = stype == "log" and min(left, right) > 0
    a, b = (math.log10(left), math.log10(right)) if lg else (left, right)
    n0, n1 = a + (b - a) * frac[0], a + (b - a) * frac[1]
    return (10 ** n0, 10 ** n1) if lg else (n0, n1)


def open_hybrid_session(image: Path, rows, entry: dict, settings: dict):
    """AssistedSession of one curve traced with the hybrid trace. A curve that uses part of a wide track
    (scale_frac, the half-track curves) is traced in that part only, with the scale values at its edges."""
    from pylogdigitizer.assisted_tracing import AssistedSession
    from pylogdigitizer.hybrid_trace import stiff_trace_kw
    from pylogdigitizer.line_styles import LINE_TRACE_PRESET
    from pylogdigitizer.workflows import _norm_scale_frac
    name, track = entry["name"], entry["track"]
    fam = entry.get("family") if entry.get("family") in ("GR", "SP", "DT", "RES") else cr.family_of(name)
    kw = dict(LINE_TRACE_PRESET); kw.update(stiff_trace_kw(fam or name))
    if rows is None:                       # a straightened section image
        kw["grid_removed"] = "straight"
    if entry.get("line_style"):            # the header's line style: other ink costs a little more (prefer_cost)
        kw["prefer_style"] = entry["line_style"]
    extra = dict(entry.get("trace") or {}); use_hatch = bool(extra.pop("use_hatch", False))
    kw.update(extra)
    left, right = float(entry["left"]), float(entry["right"]); stype = entry.get("scale_type") or "linear"
    backup = list(entry["backup"]) if entry.get("backup") is not None else None
    wrap = entry.get("wrap_side") or ("left" if left > right else "right")
    frac = _norm_scale_frac(entry.get("scale_frac"))
    if frac:
        left, right = _frac_scale(left, right, stype, frac)
        if backup:
            backup = list(_frac_scale(float(backup[0]), float(backup[1]), stype, frac))
    if backup:
        kw["wrap"] = wrap
    s = AssistedSession(str(image), curve=name, track=track, scale=(left, right), scale_type=stype, backup=backup,
                        wrap_side=wrap, use_hatch=use_hatch, first_depth=entry.get("first_depth"), label_interval=entry.get("label_interval"),
                        use_ocr=settings.get("use_ocr", True), rows=tuple(rows) if rows else None, trace_kw=kw,
                        bridge_text=bool(settings.get("text_bridge", True)))
    s.open()
    dr = entry.get("depth_range")
    if s.dm is None and s.depth_sections and dr:      # several log sections on the sheet: the one over the depth range
        def overlap(sec):
            a, b = sorted((float(sec.get("top", sec.get("depth_top", 0))), float(sec.get("base", sec.get("depth_base", 0)))))
            return min(b, max(dr)) - max(a, min(dr))
        try:
            best = max(s.depth_sections, key=overlap)
            s.set_depth_section(int(best.get("index", s.depth_sections.index(best))))
        except Exception as ex:
            s.errors["depth_section"] = str(ex)
    if s.dm is None or s.L is None or track not in s.L.track_names:
        raise RuntimeError("section not readable: " + "; ".join(f"{k}: {v}" for k, v in s.errors.items()))
    box = None
    if frac:
        L = s.L; li, ri = L.edge_names.index(track + ".left"), L.edge_names.index(track + ".right")
        xl, xr = float(np.median(L.edges[:, li])), float(np.median(L.edges[:, ri]))
        box = (xl + frac[0] * (xr - xl), xl + frac[1] * (xr - xl))
    s.set_section(track=track, box=box, depth_range=tuple(dr) if dr else None)
    s.trace_kw["exclude_cols"] = [(0, 6), (s.width - 6, s.width + 2)]
    s.auto_trace(skip_empty=False)
    return s


def text_boxes_info(boxes) -> list:
    """Text boxes the first trace was joined across, as stored in the curve's info: [[row0, row1, x0, x1, confidence %]] in panel pixels."""
    return [[int(d["r0"]), int(d["r1"]), int(d["x0"]), int(d["x1"]), int(round(100 * float(d["conf"])))] for d in boxes]


def panel_geometry(s, step: int = 16) -> dict | None:
    """Where the panel of a tracing session sits on its section: the left and right edge (section x) every step rows."""
    try:
        H = int(np.asarray(s.pan).shape[0]); row0 = float(s.section["rows"][0])
        left, right = s._edges(row0 + np.arange(0, H + step, step))
        return dict(kind=s.section["kind"], row0=row0, step=step, width=int(s.width), left=left, right=right)
    except Exception:
        return None


def trace_hybrid(image: Path, rows, entry: dict, settings: dict) -> dict:
    """The hybrid trace (see hybrid_trace). Returns dict(depth, value, panel, clean, x, panel_rows, stats, panel_scale)."""
    from pylogdigitizer.workflows import color_curve_values
    s = open_hybrid_session(image, rows, entry, settings)
    T = s.T
    d, v = color_curve_values(s, True, None)
    prow = np.asarray(T["rows"], float) - float(s.section["rows"][0])
    clean = np.asarray(T.get("traced_panel") if T.get("traced_panel") is not None else s.pan).astype(bool)
    sc = dict(left=s.scale["left"], right=s.scale["right"], type=s.scale["type"], backup=s.scale.get("backup"),
              wrap_side=s.scale.get("wrap_side"))
    labels = np.asarray(s.L.label_rows, float) - float(s.section["rows"][0]) if s.L is not None and len(s.L.labels) else None
    return dict(depth=np.asarray(d, float), value=np.asarray(v, float), panel=s.pan, clean=clean,
                x=np.asarray(T["x"], float), panel_rows=prow, stats=s.hybrid_stats or {}, panel_scale=sc,
                half=bool(entry.get("scale_frac")), label_rows=labels, geo=panel_geometry(s), text_boxes=list(s.text_boxes))


TRACERS: dict[str, Callable] = {"hybrid": trace_hybrid, "conventional": trace_conventional}


def put_mask(store: ProjectStore, name: str, mask) -> None:
    m = np.asarray(mask, bool)
    store.put_array(name, np.packbits(m, axis=1)); store.put_array(name + "_shape", np.asarray(m.shape, np.int64))


def get_mask(store: ProjectStore, name: str):
    if not store.has_array(name):
        return None
    h, w = (int(v) for v in store.get_array(name + "_shape"))
    return np.unpackbits(store.get_array(name), axis=1, count=w)[:h].astype(bool)


def fill_level(settings: dict) -> int:
    """1 traced, 2 retraced, 3 estimated."""
    return FILL_LEVELS.index(settings.get("fill", "retraced")) + 1


def load_traced_curve(store: ProjectStore, cid: str, info: dict | None = None, with_mask: bool = True):
    """The stored stage-B trace of one curve, sorted by depth: (depth, value, source, per, ctx).
    value and source are copies (apply_fixes changes them in place). per = the per-sample arrays (fill, x, prow);
    ctx = what apply_fixes needs to re-trace anchors and apply wrap marks (the track image mask, panel rows, x, scale);
    with_mask=False leaves the (large) track image mask out until it is needed."""
    if info is None:
        info = store.curve(cid)["info"]
    d = store.get_array(f"B/{cid}/depth"); v = store.get_array(f"B/{cid}/value").copy()
    src = store.get_array(f"B/{cid}/source").copy()
    n = len(d); o = np.argsort(d); d, v, src = d[o], v[o], src[o]
    per = {k: store.get_array(f"B/{cid}/{k}") for k in ("fill", "x", "prow") if store.has_array(f"B/{cid}/{k}")}
    per = {k: a[o] for k, a in per.items() if len(a) == n}
    ctx = dict(clean=get_mask(store, f"B/{cid}/clean") if with_mask else None, prow=per.get("prow"), x=per.get("x"),
               scale=info.get("panel_scale"), width=info.get("panel_width"))
    return d, v, src, per, ctx


def fill_traced_gaps(v: np.ndarray, src: np.ndarray, per: dict, settings: dict) -> None:
    """Level 2 of the fill: the image re-trace of the gaps between confident ends, in place."""
    if fill_level(settings) >= 2 and "fill" in per:
        m = ~np.isfinite(v) & np.isfinite(per["fill"])
        v[m] = per["fill"][m]; src[m] = SOURCE_RETRACED


def build_curve(store: ProjectStore, cid: str, info: dict | None, name: str, settings: dict, fixes: bool = True):
    """One traced curve as stage C sees it, sorted by depth: (depth, value, source, fixes_info). The gaps are filled per the
    fill level and, when fixes=True, the hand fixes are applied."""
    d, v, src, per, ctx = load_traced_curve(store, cid, info)
    fill_traced_gaps(v, src, per, settings)
    fx = apply_fixes(store, name, d, v, src, ctx) if fixes else dict(pending_anchors=0, retraced_anchors=0, wrap_marks=0, voids=[])
    return d, v, src, fx


def apply_fixes(store: ProjectStore, curve: str, depth: np.ndarray, value: np.ndarray, source: np.ndarray,
                ctx: dict | None = None, *, retrace_cache=None) -> dict:
    """Apply the anchors of one curve (well-level name; anchors are by depth, so only those inside this
    section's depth range count), each with its own settings, in place.
    'retrace' points: the curve is re-traced on the grid-removed track image within each anchor's own effect_ft,
    through the anchor (a hard waypoint). Wrap marks: the range is read one scale width further out.
    A 'drag' point pulls the line through the point, tapering to zero over its own effect_ft each side.
    'void' empties its depth range (last, so it always wins). ctx = dict(clean, prow, x, scale, width)
    of the traced section; without it re-trace points and wrap marks are only counted (pending)."""
    out = dict(pending_anchors=0, retraced_anchors=0, wrap_marks=0, voids=[])
    fin = depth[np.isfinite(depth)]
    if not len(fin):
        return out
    anchors = store.list_anchors(curve, depth_range=(float(fin.min()), float(fin.max())))
    ctx = ctx or {}
    ok_img = ctx.get("clean") is not None and ctx.get("scale") and ctx.get("prow") is not None and len(ctx["prow"]) == len(value)
    ret = [a for a in anchors if a.kind == "point" and a.settings.get("method", "retrace") != "drag"]
    if ret and ok_img:
        nv, ch = gf.retrace_anchors(ctx["clean"], ctx["prow"], depth, value, ctx["scale"], ret, cache=retrace_cache)
        value[ch] = nv[ch]; source[ch & np.isfinite(nv)] = SOURCE_RETRACED
        out["retraced_anchors"] = len(ret)
    elif ret:
        out["pending_anchors"] += len(ret)
    wr = [a for a in anchors if a.kind == "wrap"]
    if wr and ok_img and ctx.get("x") is not None:
        nv = gf.apply_wraps(value, ctx["x"], depth, ctx["scale"], int(ctx["width"]), wr, clean=ctx["clean"], prow=ctx["prow"])
        ch = np.isfinite(nv) & ~np.isclose(np.nan_to_num(nv), np.nan_to_num(value))
        value[:] = nv; source[ch & np.isnan(source)] = SOURCE_TRACED
        out["wrap_marks"] = len(wr)
    elif wr:
        out["pending_anchors"] += len(wr)
    for a in anchors:
        s = a.settings
        if a.kind == "point" and s.get("method") == "drag":
            e = float(s["effect_ft"])
            w = np.clip(1.0 - np.abs(depth - a.depth_ft) / e, 0.0, 1.0)
            k = int(np.argmin(np.abs(depth - a.depth_ft)))
            base = value[k] if np.isfinite(value[k]) else a.value
            m = w > 0
            value[m] = np.where(np.isfinite(value[m]), value[m], base) + w[m] * (a.value - base)
            source[m & np.isnan(source)] = SOURCE_TRACED
    for a in anchors:
        if a.kind == "void":
            m = (depth >= a.depth_ft) & (depth <= a.depth_end_ft)
            value[m] = np.nan; source[m] = np.nan
            out["voids"].append((float(a.depth_ft), float(a.depth_end_ft)))
    return out


# ---------------------------------------------------------------------------- the project
class Project:
    """One well. ``Project("W1.pld").add_scan("scan.tif")``, set a curve map, then ``run()``."""

    def __init__(self, path, well: str | None = None, progress: Callable | None = None):
        self.store = open_project(path, well=well)
        self.progress = Progress(progress)

    def close(self):
        self.store.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- inputs
    @property
    def settings(self) -> dict:
        return {**DEFAULT_SETTINGS, **(self.store.get_meta("settings") or {})}

    def update_settings(self, **kw) -> dict:
        bad = set(kw) - set(DEFAULT_SETTINGS)
        if bad:
            raise KeyError(f"unknown settings {sorted(bad)}; known: {sorted(DEFAULT_SETTINGS)}")
        if "fill" in kw and kw["fill"] not in FILL_LEVELS:
            raise ValueError(f"fill must be one of {FILL_LEVELS}")
        s = {**(self.store.get_meta("settings") or {}), **kw}
        self.store.put_meta("settings", s)
        return self.settings

    def add_scan(self, path) -> dict:
        p = Path(path).resolve()
        if not p.exists():
            raise FileNotFoundError(p)
        scans = [s for s in self.store.get_meta("scans", []) if s["path"] != str(p)]
        st = p.stat()
        rec = dict(path=str(p), name=p.name, size=st.st_size, mtime=round(st.st_mtime, 1))
        self.store.put_meta("scans", scans + [rec])
        from .fix_link import import_manual_json, import_old_state
        if any(p.parent.glob("*.manual.json")):
            rec["imported_manual"] = import_manual_json(self.store, p.parent, p.stem)
        if any(p.parent.glob("*.session.json")) or any(p.parent.glob("*.status.json")):
            rec["imported_old"] = import_old_state(self.store, p.parent, p.stem)
        return rec

    def proposed_curve_map(self) -> list[dict]:
        """The curve map the rules propose (A2), one entry per curve and selected section. Review it, edit it if
        needed, then confirm it with confirm_curve_map()."""
        out = []
        for s in self.store.list_sections():
            if s["info"].get("triage", {}).get("selected"):
                out += (self.store.get_meta(f"proposal/{s['id']}") or {}).get("curves", [])
        return out

    def confirm_curve_map(self, curves: list[dict] | None = None) -> list[dict]:
        """Confirm the curve map once per well (default: the current proposal as it is). Tracing (B) waits for this."""
        curves = self.proposed_curve_map() if curves is None else curves
        if not curves:
            raise ValueError("no curves to confirm: run A and A2 first, or pass the curves")
        self.set_curve_map(curves)
        return curves

    @property
    def curve_map_confirmed(self) -> bool:
        return bool(self.store.get_meta("curve_map_confirmed"))

    def set_curve_map(self, curves: list[dict]) -> None:
        """Confirmed curves to trace: dicts with name, track, left, right and optional unit, scale_type, backup,
        wrap_side, first_depth, depth_range, width, section (a section id; default every selected section)
        and trace (extra tracer settings for this curve only)."""
        for c in curves:
            miss = {"name", "track", "left", "right"} - set(c)
            if miss:
                raise ValueError(f"curve {c.get('name')!r} misses {sorted(miss)}")
        keys = [(c.get("section"), c["name"]) for c in curves]
        if len(set(keys)) != len(keys):
            raise ValueError(f"curve names must be unique per section: {[k[1] for k in keys]}")
        with self.store.batch():
            self.store.put_meta("curve_map", curves)
            self.store.put_meta("curve_map_confirmed", dict(at=time.time(), n=len(curves), rules_version=cr.RULES_VERSION))

    # -- running
    def run(self, stages=None, redo: bool = False) -> dict:
        """Run the given stages (default all) in order; finished items are skipped unless redo=True
        or their inputs changed. Returns {stage: {done, skipped, failed, waiting}}."""
        todo = [s for s in STAGES if stages is None or s in stages]
        out = {}
        for st in todo:
            out[st] = getattr(self, "_stage_" + st)(redo)
        return out

    def status(self) -> dict:
        res = {}
        for st in STAGES:
            items = self.store.stage_items(st)
            c = {}
            for v in items.values():
                c[v["status"]] = c.get(v["status"], 0) + 1
            res[st] = c
        return res

    def _items(self, stage: str, items: list, work: Callable, redo: bool) -> dict:
        """Run ``work(item_key, payload) -> (status, info)`` for each (key, payload, sig) item, resumable."""
        N = len(items); counts = dict(done=0, skipped=0, failed=0, waiting=0)
        for n, (key, payload, sig) in enumerate(items, 1):
            old = self.store.stage(stage, key)
            if not redo and old and old["status"] in ("done", "waiting", "skipped") and old["info"].get("sig") == sig:
                counts["skipped"] += 1
                self.progress(stage, n, N, f"{key} (already {old['status']})")
                continue
            t0 = time.time()
            try:
                status, info = work(key, payload)
            except Exception as e:
                status, info = "failed", dict(error=f"{type(e).__name__}: {e}", where=traceback.format_exc(limit=3)[-600:])
            info.update(sig=sig, seconds=round(time.time() - t0, 2))
            self.store.set_stage(stage, key, status, **info)
            counts["done" if status == "done" else ("failed" if status == "failed" else "waiting")] += 1
            note = info.get("note") or info.get("error") or ""
            self.progress(stage, n, N, f"{key} {status}" + (f": {note}" if note else ""))
        if N == 0:
            self.progress(stage, 0, 0, "nothing to do")
        return counts

    def _done_sig(self, stage, key):
        s = self.store.stage(stage, key)
        return None if s is None or s["status"] != "done" else s["updated"]

    # -- A: sections and straighten transforms
    def _stage_A(self, redo):
        S = self.settings
        items = [(sc["name"], sc, _sig(sc, S["find_sections"], S["straighten"])) for sc in self.store.get_meta("scans", [])]

        def work(key, sc):
            from pylogdigitizer.scan_io import load_ink
            ink = load_ink(sc["path"])
            H = ink.shape[0]
            runs = find_log_runs(ink) if S["find_sections"] else []
            note = "" if runs else "no separate log sections found: the whole scan is one section"
            runs = runs or [(0, H)]
            stem = Path(sc["name"]).stem
            for old in self.store.list_sections():
                if old["scan"] == sc["path"]:
                    self.store.delete_arrays(f"A/{old['id']}/")
            secs = []
            for k, (r0, r1) in enumerate(runs, 1):
                sid = f"{stem}_s{k}"
                info = dict(straightened=False)
                if S["straighten"] != "off":
                    from pylogdigitizer import straighten as sg
                    try:
                        lat, _ = sg.detect(ink[r0:r1])
                        if not sg.is_flat(lat):
                            with self.store.batch():
                                for nm in ("X", "Y", "u", "v"):
                                    self.store.put_array(f"A/{sid}/lattice_{nm}", getattr(lat, nm))
                            info = dict(straightened=True, lattice_shape=list(lat.shape))
                    except Exception as e:
                        info["straighten_note"] = f"not straightened ({type(e).__name__}: {e})"
                self.store.put_section(sid, sc["path"], int(r0), int(r1), **info)
                secs.append(sid)
            return "done", dict(sections=secs, note=note)

        return self._items("A", items, work, redo)

    # -- A2: triage, section choice and curve map proposal
    def _stage_A2(self, redo):
        S = self.settings; cmap = self.store.get_meta("curve_map", [])
        items = []
        for s in self.store.list_sections():
            fd = next((c.get("first_depth") for c in cmap if c.get("first_depth") is not None
                       and c.get("section") in (None, s["id"])), None)
            items.append((s["id"], (s, fd), _sig(self._done_sig("A", Path(s["scan"]).name), fd, S["use_ocr"], S["families"],
                                                 S["read_header"], cr.RULES_VERSION)))

        def work(sid, payload):
            s, fd = payload
            from pylogdigitizer import workflows as wf
            img, rows = section_image(self.store, sid)
            L = wf.analyze_layout(img, rows=rows)
            tri = dict(tracks=L.track_names, n_labels=int(len(L.labels)), label_mode=L.label_mode,
                       n_depth_lattices=max(1, len(L.sections)))
            try:
                dm, anc, res, checks = wf.calibrate_depth(L, L.track_names[0], first_depth=fd, use_ocr=S["use_ocr"])
                lr = L.label_rows
                tri["depth_top"], tri["depth_bottom"] = round(float(dm(lr[0])), 1), round(float(dm(lr[-1])), 1)
                tri["depth_err_ft"] = checks.get("loo_max_ft")
            except Exception as e:
                tri["depth_note"] = f"{type(e).__name__}: {e}"[:200]
            tri["is_log"] = bool(tri["tracks"]) and tri["n_labels"] >= 3
            note = ""
            if tri["is_log"] and S["read_header"]:
                try:
                    P = cr.propose_curves(img, rows=rows, layout=L, families=tuple(S["families"]), section=sid)
                    self.store.put_meta(f"proposal/{sid}", P)
                    tri["header_names"] = P["header_names"]; tri["families"] = P["families"]
                    tri["has_target"] = bool(P["families"]) if P["header_names"] else None
                    note = f"proposed {len(P['curves'])} curves: " + ", ".join(f"{c['name']} ({c['family']})" for c in P["curves"])
                except Exception as e:
                    note = f"curve map proposal failed ({type(e).__name__}: {e})"[:200]
            sel = tri["is_log"] and tri.get("has_target") is not False
            tri["selected"] = sel
            tri["reason"] = "" if sel else ("header read: none of the wanted curves" if tri["is_log"] else "not a log / no depth labels")
            self.store.update_section(sid, triage=tri)
            return ("done" if sel else "skipped"), dict(note=note or tri["reason"])

        counts = self._items("A2", items, work, redo)
        if S["depth_window"]:
            self._select_sections(S["depth_window"], S["max_sections"])
        return counts

    def _select_sections(self, window, max_n: int, min_overlap: float = 100.0, min_added: float = 200.0) -> None:
        """Keep the section(s) that best cover the depth window: the first pick has the most overlap, a second one
        only when it adds at least min_added ft. Ties: wanted curves found > more families > smaller depth error."""
        lo, hi = float(min(window)), float(max(window))
        secs = [s for s in self.store.list_sections() if s["info"].get("triage", {}).get("is_log")]
        iv = lambda t: (max(t.get("depth_top", hi), lo), min(t.get("depth_bottom", lo), hi))
        union = lambda L: sum(b - a for a, b in _merge_iv(L))
        covered, picked = [], []
        for k in range(max_n):
            best, key = None, None
            for s in secs:
                t = s["info"]["triage"]
                if s["id"] in picked or t.get("has_target") is False or "depth_top" not in t:
                    continue
                g = union(covered + [iv(t)]) - union(covered)
                if g < (min_overlap if k == 0 else min_added):
                    continue
                kk = (round(g / 50.0), t.get("has_target") is True, len(t.get("families") or []), -(t.get("depth_err_ft") or 99.0))
                if key is None or kk > key:
                    best, key = s, kk
            if best is None:
                break
            picked.append(best["id"]); covered.append(iv(best["info"]["triage"]))
            if union(covered) >= 0.95 * (hi - lo):
                break
        for s in self.store.list_sections():
            t = dict(s["info"].get("triage", {}))
            if t.get("selected") and s["id"] not in picked:
                t.update(selected=False, reason=f"not needed for {lo:g}-{hi:g} ft (outside, duplicate or adds too little)")
                self.store.update_section(s["id"], triage=t)

    # -- B: trace (only with a confirmed curve map)
    def _stage_B(self, redo):
        S = self.settings; cmap = self.store.get_meta("curve_map", [])
        if not cmap or not self.curve_map_confirmed:
            n = len(self.proposed_curve_map())
            msg = (f"waiting: review and confirm the proposed curve map ({n} curves)" if n
                   else "waiting: confirm the curve map (curves, tracks and scales) first")
            self.store.set_stage("B", "curve map", "waiting", note=msg)
            self.progress("B", 0, 0, msg)
            return dict(done=0, skipped=0, failed=0, waiting=1)
        items = []
        for s in self.store.list_sections():
            if not s["info"].get("triage", {}).get("selected"):
                continue
            for c in cmap:
                if c.get("section") not in (None, s["id"]):
                    continue
                key = f"{s['id']}/{c['name']}"
                items.append((key, (s["id"], c), _sig(c, S["trace_method"], self._done_sig("A2", s["id"]), cr.RULES_VERSION,
                                                      *([] if S.get("text_bridge", True) else ["no text bridge"]))))
        tracer = TRACERS[S["trace_method"]]

        def work(key, payload):
            sid, c = payload
            img, rows = section_image(self.store, sid)
            R = tracer(img, rows, c, S)
            d, v = R["depth"], R["value"]
            if R.get("panel") is not None:
                save_panel(self.store, key, R["panel"])
            notes = []
            if R.get("panel") is not None:
                e = cr.empty_track(R["panel"], R["x"])
                if e["empty"]:
                    self.store.db.execute("DELETE FROM curves WHERE id=?", (key,))
                    return "skipped", dict(note=f"track looks empty (trace on grid lines {e['on_grid']:.0%}, spread {e['spread']:.0f} px"
                                                + (", along the track border" if e["at_edge"] else "") + "): not kept", **e)
                v, cut_note = cr.grid_cut(R["panel"], R["panel_rows"], v, R.get("label_rows"))
                if cut_note:
                    notes.append(cut_note)
            if c.get("scale_frac"):
                notes.append("curve uses part of the track: traced in that part only" if R.get("half") else
                             "curve uses part of the track: traced across the whole track (conventional tracer)")
            st = R.get("stats") or {}
            if st.get("runs") is not None:
                notes.append(f"hybrid: {st.get('spikes', 0)} spikes kept, {st.get('jumps', 0)} jumps replaced, "
                             f"{100 * st.get('retraced_frac', 0):.0f}% re-traced")
            fill = None
            if R.get("clean") is not None and R.get("panel_scale"):
                fill, flog = gf.retrace_gaps(R["clean"], R["panel_rows"], d, v, R["panel_scale"], S["max_gap_ft"])
            ok = np.isfinite(v)
            with self.store.batch():
                self.store.put_array(f"B/{key}/depth", d)
                self.store.put_array(f"B/{key}/value", v)
                self.store.put_array(f"B/{key}/source", np.where(ok, SOURCE_TRACED, np.nan))
                if R.get("panel_rows") is not None and len(R["panel_rows"]) == len(d):     # for the notebook editor
                    self.store.put_array(f"B/{key}/x", R["x"]); self.store.put_array(f"B/{key}/prow", R["panel_rows"])
                if fill is not None:
                    self.store.put_array(f"B/{key}/fill", fill)
                if R.get("clean") is not None:
                    put_mask(self.store, f"B/{key}/clean", R["clean"])
                if R.get("panel") is not None:                                      # the picture under the curve in the editor
                    from .panel_layers import save_panel_images
                    save_panel_images(self.store, key, R["panel"], R.get("geo"))
                extra = dict(panel_scale=R["panel_scale"], panel_width=int(np.asarray(R["clean"]).shape[1])) if R.get("panel_scale") else {}
                if R.get("geo"):
                    extra["panel_geo"] = {k: R["geo"][k] for k in ("kind", "row0", "step", "width")}
                # one dict: curve-map columns, then the traced results (a curve map row may carry columns such
                # as section, n or notes; the section is the row's own sid, the traced results win)
                if R.get("text_boxes"):
                    extra["text_boxes"] = text_boxes_info(R["text_boxes"])
                info = {**{k: x for k, x in c.items() if k not in ("name", "section")}, **extra, "n": int(len(d)),
                        "traced": int(ok.sum()), "depth_top": float(np.nanmin(d)) if len(d) else None,
                        "depth_bottom": float(np.nanmax(d)) if len(d) else None, "notes": notes}
                self.store.put_curve(sid, c["name"], **info)
            return "done", dict(samples=int(ok.sum()), note="; ".join(notes))

        return self._items("B", items, work, redo)

    # -- C: anchors, depth grid, gap fill
    def _stage_C(self, redo):
        S = self.settings
        items = []
        for c in self.store.list_curves():
            rng = (c["info"].get("depth_top"), c["info"].get("depth_bottom")) if "info" in c else (c.get("depth_top"), c.get("depth_bottom"))
            anchors = [a.to_dict() for a in self.store.list_anchors(c["name"], depth_range=rng if None not in rng else None)]
            items.append((c["id"], c, _sig(self._done_sig("B", c["id"]), [(a["id"], a["modified"]) for a in anchors],
                                           S["step_ft"], S["fill"], S["max_gap_ft"])))

        def work(cid, c):
            from pylogdigitizer.las_export import resample
            info = c.get("info") or c
            level = fill_level(S)
            d, v, src, fx = build_curve(self.store, cid, info, c["name"], S)
            if np.isfinite(v).sum() < 2:
                return "failed", dict(error="fewer than 2 traced samples")
            g, gv = resample(d, v, S["step_ft"])
            _, gs = resample(d, np.where(np.isfinite(v), src, np.nan), S["step_ft"])
            gs = np.where(np.isfinite(gv), np.rint(gs), np.nan)
            if level >= 3:                            # level 3: estimated values (mix) for what is still empty
                others = {}
                for oc in self.store.list_curves(c.get("section")):
                    if oc["id"] == cid or not self.store.has_array(f"B/{oc['id']}/depth"):
                        continue
                    od, ov = self.store.get_array(f"B/{oc['id']}/depth"), self.store.get_array(f"B/{oc['id']}/value")
                    oo = np.argsort(od); og, ogv = resample(od[oo], ov[oo], S["step_ft"])
                    col = np.full(len(g), np.nan); idx = np.round((og - g[0]) / S["step_ft"]).astype(int)
                    ok_ = (idx >= 0) & (idx < len(g)); col[idx[ok_]] = ogv[ok_]; others[oc["name"]] = col
                ev = gf.estimate_gaps(gv, S["step_ft"], S["max_gap_ft"], others=others, name=c["name"])
                for a0, a1 in fx["voids"]:
                    ev[(g >= a0) & (g <= a1)] = np.nan
                new = ~np.isfinite(gv) & np.isfinite(ev)
                gv = np.where(new, ev, gv); gs = np.where(new, SOURCE_ESTIMATED, gs)
            with self.store.batch():
                self.store.put_array(f"C/{cid}/depth", g)
                self.store.put_array(f"C/{cid}/value", gv)
                self.store.put_array(f"C/{cid}/source", gs)
            note = f"{fx['pending_anchors']} fixes not applied (no track image)" if fx["pending_anchors"] else ""
            fx = {k: x for k, x in fx.items() if k != "voids"}
            return "done", dict(samples=int(np.isfinite(gv).sum()), note=note, **fx)

        return self._items("C", items, work, redo)

    # -- D: merge sections into one well curve set and write the LAS
    def _stage_D(self, redo):
        S = self.settings
        curves = [c for c in self.store.list_curves() if self._done_sig("C", c["id"])]
        sig = _sig([(c["id"], self._done_sig("C", c["id"])) for c in curves], S["step_ft"], S["out_dir"])
        items = [("well", curves, sig)] if curves else []

        def work(_, curves):
            from pylogdigitizer.las_export import write_las
            step = S["step_ft"]
            by, units = {}, {}
            for c in curves:
                d = self.store.get_array(f"C/{c['id']}/depth")
                v = self.store.get_array(f"C/{c['id']}/value"); s = self.store.get_array(f"C/{c['id']}/source")
                by.setdefault(c["name"], []).append((d, v, s))
                units[c["name"]] = c["info"].get("unit") or ""
                units[c["name"] + "_SRC"] = "flag"
            lo = min(d[0] for L in by.values() for d, _, _ in L); hi = max(d[-1] for L in by.values() for d, _, _ in L)
            grid = np.round(np.arange(math.ceil(lo / step) * step, hi + step / 2, step), 6)
            out = {}
            for name, L in by.items():
                val = np.full(len(grid), np.nan); src = np.full(len(grid), np.nan)
                for d, v, s in sorted(L, key=lambda t: -np.isfinite(t[1]).sum()):   # the fullest section wins overlaps
                    idx = np.round((d - grid[0]) / step).astype(int)
                    ok = (idx >= 0) & (idx < len(grid)) & np.isfinite(v)
                    free = ok.copy(); free[ok] = ~np.isfinite(val[idx[ok]])
                    val[idx[free]] = v[free]; src[idx[free]] = s[free]
                out[name] = val; out[name + "_SRC"] = src
            with self.store.batch():
                self.store.put_array("D/depth", grid)
                for k, a in out.items():
                    self.store.put_array(f"D/{k}", a)
                self.store.put_meta("merged_curves", sorted(by))
            od = Path(S["out_dir"]) if S["out_dir"] else self.store.path.parent
            od.mkdir(parents=True, exist_ok=True)
            p = write_las(od / f"{self.store.well}.las", grid, out, units=units, well={"WELL": self.store.well})
            return "done", dict(las=p.name, curves=sorted(by))

        return self._items("D", items, work, redo)

    # -- QC: flags, metrics, score and check spots per curve of the merged well
    def _stage_QC(self, redo):
        names = self.store.get_meta("merged_curves", []) if self._done_sig("D", "well") else []
        from .fix_link import old_review_flags
        old = old_review_flags(self.store)
        items = [("well", names, _sig(self._done_sig("D", "well"), qr.QC_VERSION, old))] if names else []

        def work(_, names):
            S = self.settings; step = S["step_ft"]
            depth = self.store.get_array("D/depth")
            cmap = self.store.get_meta("curve_map", [])
            raw, filled, fam = {}, {}, {}
            for n in names:
                v = self.store.get_array(f"D/{n}"); src = self.store.get_array(f"D/{n}_SRC")
                raw[n] = np.where(src == SOURCE_TRACED, v, np.nan); filled[n] = v
                fam[n] = next((c.get("family") for c in cmap if c["name"] == n and c.get("family")), None)
            res = qr.qc_curves(raw, filled, step, fam)
            out = {}
            with self.store.batch():
                for n, (flags, m) in res.items():
                    entries = [c for c in cmap if c["name"] == n]
                    sg = bool(entries) and all("scale" in (c.get("review") or []) for c in entries)
                    ng = bool(entries) and all("name" in (c.get("review") or []) for c in entries)
                    sg, ng = sg or old.get(n, {}).get("scale", False), ng or old.get(n, {}).get("name", False)   # older editor's flags
                    score, grade = qr.qc_score(m, sg, ng)
                    out[n] = dict(m, score=score, grade=grade, notes=qr.qc_notes(m, sg, ng), family=fam[n],
                                  scale_guessed=sg, name_guessed=ng, spots=qr.check_spots(depth, flags))
                    self.store.put_array(f"QC/{n}/flags", flags)
                self.store.put_meta("qc", out)
            return "done", dict(note=", ".join(f"{n} {out[n]['grade']} ({out[n]['score']:g})" for n in names))

        return self._items("QC", items, work, redo)

    # -- edit: review queue (the editors work on the anchors; nothing is computed here)
    def _stage_edit(self, redo):
        qc = self.store.get_meta("qc", {})
        q = sorted(qc, key=lambda n: qc[n]["score"])
        items = [(n, n, _sig(qc[n]["score"])) for n in q]

        def work(name, _):
            old = self.store.stage("edit", name)
            if old and old["status"] == "done":
                return "done", dict(note="reviewed")
            q = qc[name]
            return "waiting", dict(note=f"QC {q['grade']} ({q['score']:g}): open in the editor", score=q["score"], grade=q["grade"],
                                   notes=q.get("notes", ""), spots=q.get("spots", []))

        return self._items("edit", items, work, redo)

    def review_queue(self) -> list[dict]:
        """Curves waiting for review, worst QC score first."""
        it = self.store.stage_items("edit")
        return sorted(({"curve": k, **v["info"]} for k, v in it.items() if v["status"] == "waiting"), key=lambda r: r.get("score", 0))

    def mark_reviewed(self, name: str) -> None:
        self.store.set_stage("edit", name, "done", note="reviewed", score=self.store.get_meta("qc", {}).get(name, {}).get("score"))


def _merge_iv(iv: list) -> list:
    out = []
    for a, b in sorted(iv):
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def open_or_create(path, well: str | None = None, progress: Callable | None = None) -> Project:
    return Project(path, well=well, progress=progress)
