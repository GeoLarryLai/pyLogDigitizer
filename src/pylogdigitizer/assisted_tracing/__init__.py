# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""assisted_tracing: interactive (human-in-the-loop) digitization of one curve.

The same API drives the web editor (``web_editor``) and notebook 01, so a session saved in the
editor can be replayed in Python.

    s = AssistedSession("example_data/.../4342_crop_3260-4770.tif", curve="GR", track="track1", scale=(0, 150),
                        backup=(150, 300), use_hatch=True, las_path=".../1042553273.las")
    s.open()                      # auto layout + OCR depth calibration (errors kept in s.errors)
    s.auto_trace()                # conventional trace of the section
    s.add_anchor(row, x_sheet)    # click on the curve: re-trace only between the neighbouring anchors
    s.qc()                        # r / RMSE vs the paired LAS (if any)
    s.export_las("out.las"); s.save_training("training_data/corrections"); s.save_session("x.json")

Coordinates: ``row``/``x`` are pixels of the *working sheet* (the deskewed scan image the editor
shows). Anchors are stored as (sheet_row, x_panel) where x_panel is the column in the rectified
track panel (0 = left track edge). Depth anchors are (sheet_row, depth_ft).

Local re-trace: a new anchor re-runs the DP tracer (Rust/numba/Python backend) only on the rows
between its neighbouring anchors, at most ``window_ft`` above/below; the window ends are pinned
to the current path so the rest of the trace does not move.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np

from pylogdigitizer import workflows as wf, curve_tracing as ct, depth_calibration as dc, scale_calibration as sc
from pylogdigitizer.scan_io import load_ink
from pylogdigitizer.track_grid_detection import LayoutError
from pylogdigitizer.depth_calibration import CalibrationError

__all__ = ["AssistedSession", "SessionError", "UNITS"]
UNITS = {"GR": "API", "DT": "US/F", "ILD": "OHMM", "RHOB": "G/C3", "NPHI": "V/V", "SP": "MV", "CALI": "IN"}
SESSION_VERSION = 2


class SessionError(ValueError):
    """Wrong order of steps or bad input (message says what to do)."""


def one_value_per_row(points, step: float = 1.0, offset: float = 0.0) -> list[tuple[float, float]]:
    """Drawn points [(row, x), ..] in drawing order -> one x per row (rows ``offset + k * step``), sorted.
    Every segment between two drawn points is filled row by row, and a later pass over the same rows
    replaces the earlier one, so backtracking keeps only the last value (a log has one value per depth)."""
    pts = [(float(r) - offset, float(x)) for r, x in points]
    out: dict[int, float] = {}
    if len(pts) == 1:
        out[int(round(pts[0][0] / step))] = pts[0][1]
    for (r0, x0), (r1, x1) in zip(pts, pts[1:]):
        k0, k1 = int(round(r0 / step)), int(round(r1 / step))
        for k in (range(k0, k1 + 1) if k1 >= k0 else range(k0, k1 - 1, -1)):
            out[k] = x0 if k1 == k0 else x0 + (k - k0) / (k1 - k0) * (x1 - x0)
    return [(offset + k * step, out[k]) for k in sorted(out)]


class AssistedSession:
    def __init__(self, scan_path, curve: str = "GR", well: str = "", las_path=None, track: str | None = "track1",
                 scale=(0.0, 150.0), scale_type: str = "linear", backup=None, wrap_side: str = "right",
                 use_hatch: bool = False, first_depth: float | None = None, label_interval: float | None = None,
                 use_ocr: bool = True, auto_layout: bool = True, x_range=None, rows=None, trace_kw: dict | None = None,
                 cost_mode: str | None = None, ml_model=None, ml_model_path=None, ml_weight: float | None = None,
                 bridge_text: bool = False):
        self.scan_path = str(scan_path); self.curve = curve; self.well = well or Path(scan_path).parent.name
        self.las_path = str(las_path) if las_path else None
        self.track = track; self.first_depth = first_depth; self.label_interval = label_interval
        self.use_ocr = use_ocr; self.auto_layout = auto_layout; self.x_range = x_range; self.rows_window = rows
        self.trace_kw = dict(trace_kw or {})
        self.trace_kw.setdefault("reseed_edge_wraps", True)
        if cost_mode is not None:
            self.trace_kw["cost_mode"] = cost_mode
        if ml_model is not None or ml_model_path is not None:
            self.trace_kw["ml_model"] = ml_model if ml_model is not None else ml_model_path
        if ml_weight is not None:
            self.trace_kw["ml_weight"] = ml_weight
        self.scale = dict(left=float(scale[0]), right=float(scale[1]), type=scale_type,
                          backup=list(backup) if backup is not None else None, wrap_side=wrap_side, use_hatch=bool(use_hatch))
        self.L = None; self.ink = None; self.errors: dict[str, str] = {}
        self.dm = None; self.depth_anchors: list[tuple[float, float]] = []; self.depth_checks: dict = {}; self.depth_source = ""
        self.depth_section: int | None = None; self.depth_sections: list[dict] = []   # log sections on the sheet
        self.section: dict | None = None; self.pan = None; self.width = 0; self._prob_map = None
        self.grid_lattice = None; self._pan_raw = None; self.grid_fit = None
        self.T: dict | None = None; self.anchors: list[tuple[float, float]] = []
        self.excluded: list[tuple[float, float]] = []    # "not this curve" clicks (sheet_row, x_panel)
        self.excluded_ids: list[int] = []; self.anchor_window_ft: dict = {}
        self.prefer_stroke = True; self.other_ink_cost = 0.35
        self.backup_intervals: list[tuple[float, float]] = []   # sheet-row intervals read on the backup scale
        # sheet-row intervals where this curve's ink is hidden under another curve: the trace may run along
        # the covering curve to stay connected, but the values there are null (never another curve's reading)
        self.hidden_intervals: list[tuple[float, float]] = []
        self.present_intervals: list[tuple[float, float]] = []
        self.present_intervals_user = False
        self.print_blocks: list[tuple[float, float]] = []
        # sheet-row intervals the user said do not wrap around: read on the main scale there
        self.main_intervals: list[tuple[float, float]] = []
        # rows the user marked (mark_rows): [row0, row1, "wrapped_right" | "wrapped_left" | "no_curve"]
        self.marks: list[list] = []
        self.values = None; self.wraps = []
        self.history: list[str] = []
        # guided fixing: guide strokes [[(sheet_row, x_panel), ..], ..], answered check spots, per-edit change log
        self.strokes: list[list[tuple[float, float]]] = []
        self.decisions: list[dict] = []
        self.change_log: list[dict] = []
        self.stroke_radius_px = 6.0; self.stroke_weight = 1.0
        self._undo: list[tuple[str, dict]] = []; self._spots = None
        # text over the curve (text_over_curve): the first automatic trace joins the curve across each text box
        self.bridge_text = bool(bridge_text); self.text_boxes: list[dict] = []; self._text_cache = None

    # ------------------------------------------------------------------ open / layout
    def open(self, progress=None) -> "AssistedSession":
        """Load the sheet; auto layout + depth calibration + default section. Failures are kept in
        ``errors`` (layout / depth) so they can be fixed by hand (box section, depth clicks).
        ``progress(i, n, message)`` (optional) is called before each stage (used by the app)."""
        say = progress or (lambda *a: None)
        say(0, 3, "loading, deskewing and detecting tracks / depth labels")
        if self.auto_layout:
            try:
                self.L = wf.analyze_layout(self.scan_path, x_range=self.x_range, rows=self.rows_window)
                self.ink = self.L.ink
            except LayoutError as e:
                self.errors["layout"] = f"LayoutError: {e} - draw the track box by hand"
        if self.ink is None:
            x0, x1 = self.x_range or (None, None); r0, r1 = self.rows_window or (None, None)
            crop = None if self.x_range is None and self.rows_window is None else (x0 or 0, r0 or 0, x1, r1)
            if crop and (crop[2] is None or crop[3] is None):
                from pylogdigitizer.scan_io import read_info
                inf = read_info(self.scan_path); crop = (crop[0], crop[1], crop[2] or inf["width"], crop[3] or inf["height"])
            self.ink = load_ink(self.scan_path, crop)
        if self.L is not None:
            say(1, 3, "depth calibration" + (" (OCR of depth labels)" if self.use_ocr and dc.ocr_available(self.use_ocr if isinstance(self.use_ocr, str) else "auto") else ""))
            self._auto_depth()
            say(2, 3, "default log section")
            if self.track in (self.L.track_names if self.L else []):
                try:
                    self.set_section(track=self.track)
                except (SessionError, CalibrationError) as e:
                    self.errors["section"] = str(e)
        return self

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.ink.shape)

    def tracks(self) -> list[dict]:
        """Detected tracks as dict(name, left, right) at the median followed position (sheet px)."""
        if self.L is None:
            return []
        out = []
        for n in self.L.track_names + (["depth"] if "depth.left" in self.L.edge_names else []):
            li, ri = self.L.edge_names.index(n + ".left"), self.L.edge_names.index(n + ".right")
            out.append(dict(name=n, left=float(np.median(self.L.edges[:, li])), right=float(np.median(self.L.edges[:, ri]))))
        return out

    # ------------------------------------------------------------------ depth calibration
    def _auto_depth(self):
        try:
            # A sheet can hold several log sections (e.g. 2" and 5"): the header's depths pick
            # one, else the user clicks the section on the scan (set_depth_section). A paired
            # reference LAS is never used to choose the section or the depth window.
            self.L, (dm, anc, res, checks) = wf._pick_section(self.L, self.track or "track1", self.first_depth,
                                                              self.label_interval, self.use_ocr, depth_range=None,
                                                              section=self.depth_section)
            self.dm, self.depth_anchors, self.depth_checks = dm, [(float(r), float(d)) for r, d in anc], checks
            self.depth_source = "auto (" + str(checks.get("source", "labels")) + ")"
            if checks.get("sections"):
                self.depth_sections = checks["sections"]
            if checks.get("section_used") is not None:
                self.depth_section = int(checks["section_used"])
            self.errors.pop("depth", None); self.errors.pop("depth_section", None)
        except wf.SectionChoiceNeeded as e:
            # several sections and the header does not say which: wait for a click
            self.depth_sections = e.sections
            self.dm = None
            self.depth_anchors = []
            self.errors["depth_section"] = str(e)
        except CalibrationError as e:
            self.errors["depth"] = f"CalibrationError: {e} - click >= 2 depth labels and type their depth"

    def set_depth_section(self, index: int):
        """Use log section ``index`` (see ``depth_sections``) for the depth scale."""
        if self.L is None or not 0 <= int(index) < len(self.L.sections):
            raise SessionError(f"no log section {index}")
        self.depth_section = int(index)
        self._auto_depth()
        if "depth" in self.errors:
            raise CalibrationError(self.errors["depth"])

    def set_depth_labels(self, first_depth: float | None = None, label_interval: float | None = None, use_ocr: bool | None = None):
        """Re-run the automatic label calibration with a typed first label value / interval."""
        if self.L is None:
            raise SessionError("no automatic layout: give depth anchors with set_depth_anchors")
        self.first_depth, self.label_interval = first_depth, label_interval
        if use_ocr is not None:
            self.use_ocr = use_ocr
        self._auto_depth()
        if "depth" in self.errors:
            raise CalibrationError(self.errors["depth"])
        self._after_depth_change()

    def set_depth_anchors(self, anchors: list[tuple[float, float]]):
        """Manual depth calibration: >= 2 (sheet_row, depth_ft) pairs (piecewise linear)."""
        a = sorted((float(r), float(d)) for r, d in anchors)
        if len(a) < 2:
            raise SessionError("need >= 2 depth anchors (row, depth)")
        if np.any(np.diff([d for _, d in a]) <= 0):
            raise SessionError("depth must increase with row (check typed depths)")
        self.dm = dc.fit_depth_map(a); self.depth_anchors = a; self.depth_source = "manual"
        self.depth_checks = dict(source="manual", n_anchors=len(a), px_per_ft=round(self.dm.px_per_ft, 3))
        self.errors.pop("depth", None); self._after_depth_change()

    def _after_depth_change(self):
        self.history.append("depth")

    # ------------------------------------------------------------------ scale
    def set_scale(self, left: float, right: float, scale_type: str = "linear", backup=None,
                  wrap_side: str = "right", use_hatch: bool | None = None, frac=...):
        if scale_type not in ("linear", "log"):
            raise SessionError("scale_type must be 'linear' or 'log'")
        if scale_type == "log" and (left <= 0 or right <= 0):
            raise SessionError("log scale needs positive end values")
        keep_frac = self.scale.get("frac") if isinstance(getattr(self, "scale", None), dict) else None
        if frac is not ...:
            from pylogdigitizer.workflows import _norm_scale_frac
            keep_frac = _norm_scale_frac(frac)
        self.scale = dict(left=float(left), right=float(right), type=scale_type,
                          backup=list(backup) if backup else None, wrap_side=wrap_side,
                          use_hatch=self.scale["use_hatch"] if use_hatch is None else bool(use_hatch),
                          frac=keep_frac)
        if self.T is not None:
            self._update_values()

    # ------------------------------------------------------------------ section
    def set_section(self, track: str | None = None, box: tuple[float, float] | None = None,
                    depth_range: tuple[float, float] | None = None, rows: tuple[float, float] | None = None):
        """Choose the log section: a detected ``track`` (boundaries followed down the sheet) or a
        hand-drawn ``box`` = (x_left, x_right) sheet px; vertical extent from ``rows`` (sheet px),
        ``depth_range`` (ft, needs depth calibration) or the default label extent. Clears the trace."""
        H = self.ink.shape[0]
        if rows is not None:
            r0, r1 = rows
        elif depth_range is not None:
            if self.dm is None:
                raise SessionError("depth_range needs a depth calibration first (or give rows)")
            r0, r1 = float(self.dm.inverse(depth_range[0])), float(self.dm.inverse(depth_range[1]))
        elif self.L is not None and len(self.L.labels) >= 3:
            r0, r1 = wf.section_rows(self.L, self.depth_anchors, self.depth_checks)
        else:
            r0, r1 = 0, H
        r0, r1 = int(max(0, min(r0, r1))), int(min(H, max(r0, r1)))
        if r1 - r0 < 50:
            raise SessionError(f"section rows {r0}-{r1} too short")
        self._flag_extrapolation(r0, r1)
        if box is not None:
            x0, x1 = sorted(int(round(v)) for v in box)
            x0, x1 = max(0, x0), min(self.ink.shape[1], x1)
            if x1 - x0 < 20:
                raise SessionError("track box narrower than 20 px")
            self.section = dict(kind="box", x0=x0, x1=x1, rows=[r0, r1])
            self.pan = np.ascontiguousarray(self.ink[r0:r1, x0:x1]); self.width = x1 - x0
        else:
            if self.L is None or track not in self.L.track_names:
                raise SessionError(f"track {track!r} not detected; detected: {self.L.track_names if self.L else []} - draw a box")
            self.track = track; w = self.L.width_of(track)
            self.section = dict(kind="track", track=track, rows=[r0, r1], width=w)
            self.pan = self.L.panel(track, (r0, r1), w); self.width = w
        self.T = None; self._prob_map = None; self.anchors = []; self.excluded = []; self.backup_intervals = []; self.values = None; self.wraps = []
        self.hidden_intervals = []; self.main_intervals = []; self.marks = []
        self.present_intervals = []; self.present_intervals_user = False; self.print_blocks = []
        self.grid_lattice = None; self._pan_raw = None; self.grid_fit = None
        self.strokes = []; self.decisions = []; self.change_log = []; self._undo = []; self._spots = None
        self.history.append("section")

    def _flag_extrapolation(self, r0: float, r1: float):
        """Depth beyond the first / last depth anchor is extrapolated (last resort): flag it for review
        when it reaches clearly more than one label step past the anchors (the default section
        already runs one step past the last label)."""
        self.errors.pop("depth_extrapolated", None)
        a = sorted(self.depth_anchors or [])
        if self.dm is None or len(a) < 2:
            return
        lr = self.L.label_rows if self.L is not None and len(self.L.labels) >= 3 else []
        step = float(np.median(np.diff(lr))) if len(lr) >= 3 else 100 * self.dm.px_per_ft
        past = max(a[0][0] - r0, r1 - a[-1][0], 0.0)
        if past > 1.25 * step:
            self.errors["depth_extrapolated"] = (f"depth is extrapolated up to {past / self.dm.px_per_ft:.0f} ft past the "
                                                 f"depth labels ({a[0][1]:.0f}-{a[-1][1]:.0f} ft) - check depth there "
                                                 "or add depth anchors")

    # ------------------------------------------------------------------ calibration editing (Stage 2)
    def adjust_track_edges(self, left_dx: float = 0.0, right_dx: float = 0.0):
        """Shift the followed left/right boundaries of the current track by whole-sheet offsets (px),
        or widen/narrow a hand-drawn box; re-cuts the panel (clears the trace)."""
        self._need_section()
        sec = dict(self.section)
        if sec["kind"] == "box":
            return self.set_section(box=(sec["x0"] + left_dx, sec["x1"] + right_dx), rows=tuple(sec["rows"]))
        n = sec["track"]
        li, ri = self.L.edge_names.index(n + ".left"), self.L.edge_names.index(n + ".right")
        E = np.array(self.L.edges, float); E[:, li] += float(left_dx); E[:, ri] += float(right_dx)
        if np.any(E[:, ri] - E[:, li] < 20):
            raise SessionError("track narrower than 20 px after the edit")
        self.L.edges = E
        self.edge_edits = getattr(self, "edge_edits", []) + [(n, float(left_dx), float(right_dx))]
        return self.set_section(track=n, rows=tuple(sec["rows"]))

    def grid_lines(self, min_frac: float = 0.5) -> list[float]:
        """Vertical grid-line centres in panel columns (for snapping scale clicks)."""
        from pylogdigitizer import track_grid_detection as tgd
        self._need_section()
        return [float(l["center"]) for l in tgd.vertical_lines(self.pan[: min(len(self.pan), 20000)], min_frac)]

    def scale_from_points(self, x1: float, v1: float, x2: float, v2: float, scale_type: str = "linear", **kw):
        """Manual scale: two panel columns with known values (e.g. two grid lines) -> values at the
        track edges (x = -0.5 and width - 0.5), linear or log10; then ``set_scale``."""
        if x1 == x2:
            raise SessionError("the two scale points need different x")
        f = (np.log10 if scale_type == "log" else (lambda v: v))
        if scale_type == "log" and (v1 <= 0 or v2 <= 0):
            raise SessionError("log scale needs positive values")
        a = (f(v2) - f(v1)) / (x2 - x1)
        g = lambda x: f(v1) + a * (x - x1)
        inv = (lambda y: float(10 ** y)) if scale_type == "log" else float
        left, right = inv(g(-0.5)), inv(g(self.width - 0.5))
        self.set_scale(round(left, 6), round(right, 6), scale_type, **kw)
        return left, right

    def depth_residuals(self) -> list[dict]:
        """Leave-one-out check of manual depth anchors: predicted depth of each anchor from the others."""
        from pylogdigitizer import depth_calibration as dcal
        a = list(self.depth_anchors); out = []
        for i, (r, d) in enumerate(a):
            rest = a[:i] + a[i + 1:]
            if len(rest) < 2:
                out.append(dict(row=r, depth=d, loo_ft=None)); continue
            pred = float(dcal.fit_depth_map(rest)(r))
            out.append(dict(row=r, depth=d, loo_ft=round(pred - d, 3)))
        return out

    def _edges(self, rows):
        rows = np.asarray(rows, float)
        if self.section["kind"] == "box":
            return np.full(rows.shape, float(self.section["x0"])), np.full(rows.shape, float(self.section["x1"]))
        n = self.section["track"]
        li, ri = self.L.edge_names.index(n + ".left"), self.L.edge_names.index(n + ".right")
        return np.interp(rows, self.L.centers, self.L.edges[:, li]), np.interp(rows, self.L.centers, self.L.edges[:, ri])

    def _sheet_to_raw(self, row, x):
        l, r = self._edges(row)
        if self.section["kind"] == "box":
            return np.asarray(x, float) - l
        return (np.asarray(x, float) - l) / (r - l) * self.width - 0.5

    def _raw_to_sheet(self, row, xp):
        l, r = self._edges(row)
        if self.section["kind"] == "box":
            return l + np.asarray(xp, float)
        return l + (np.asarray(xp, float) + 0.5) / self.width * (r - l)

    def sheet_to_panel(self, row, x):
        """Sheet (row, x) -> panel column (inverse of track_grid_detection.rectify, then of the
        grid lattice when the section is grid-rectified)."""
        xr = self._sheet_to_raw(row, x)
        lat = getattr(self, "grid_lattice", None)
        if lat is None:
            return xr
        rr = np.asarray(row, float) - self.section["rows"][0]
        return lat.to_rectified(np.broadcast_to(xr, np.broadcast(xr, rr).shape), np.broadcast_to(rr, np.broadcast(xr, rr).shape))[0]

    def panel_to_sheet(self, row, xp):
        lat = getattr(self, "grid_lattice", None)
        if lat is not None:
            rr = np.asarray(row, float) - self.section["rows"][0]
            b = np.broadcast(np.asarray(xp, float), rr).shape
            xp = lat.to_sheet(np.broadcast_to(np.asarray(xp, float), b), np.broadcast_to(rr, b))[0]
        return self._raw_to_sheet(row, xp)

    # ------------------------------------------------------------------ grid rectification + grid-line values (0.1.3)
    def rectify_grid(self, lattice=None, **kw) -> dict:
        """Detect the vertical grid lines of the current section, straighten them (x-warp per row,
        piecewise bilinear between lines; depth is left to the depth calibration) and re-cut the
        panel in rectified space. ``lattice`` (dict) applies an edited lattice instead. Clears the trace."""
        from pylogdigitizer import grid_rectify as gr
        self._need_section()
        raw = getattr(self, "_pan_raw", None)
        if raw is None:
            raw = self.pan
        if lattice is not None:
            lat = gr.Lattice.from_dict(lattice) if isinstance(lattice, dict) else lattice
        else:
            lat = gr.detect_lattice(raw, **kw)
            if lat is None or lat.X.shape[1] < 3:
                raise SessionError("fewer than 3 vertical grid lines found in this section")
        lat = gr.x_only(lat, raw.shape)   # depth stays with the depth calibration
        before = lat.residual()
        self._pan_raw = raw
        self.pan = np.ascontiguousarray(gr.rectify_image(raw, lat, raw.shape))
        self.grid_lattice = lat
        self.T = None; self._prob_map = None; self.anchors = []; self.excluded = []; self.values = None; self.wraps = []
        self.strokes = []; self.decisions = []; self.change_log = []; self._undo = []; self._spots = None
        self.history.append("rectify_grid")
        return dict(lines=lat.u.tolist(), n_rows=int(len(lat.v)), warp_px=before)

    def unrectify_grid(self):
        if getattr(self, "_pan_raw", None) is not None:
            self.pan = self._pan_raw; self._pan_raw = None; self.grid_lattice = None
            self.T = None; self.values = None; self.history.append("unrectify_grid")

    def grid_values(self, labels=None, kind: str | None = None, apply: bool = True) -> dict:
        """Value of every vertical grid line from labels [(panel_x, value)] (default: the current
        scale ends, so the detected lines get their implied values), with consistency warnings.
        ``apply`` sets the track scale from the fit (exact at the edges in rectified space)."""
        from pylogdigitizer import grid_values as gv
        self._need_section()
        lx = self.grid_lines() if getattr(self, "grid_lattice", None) is None else list(self.grid_lattice.u)
        sc_ = self.scale
        if not labels:
            labels = [(-0.5, sc_["left"]), (self.width - 0.5, sc_["right"])]
            kind = kind or sc_["type"]
        if len(lx) < 2:   # no clean straight lines (warped, unrectified): the labels are the knots
            lx = sorted(float(x) for x, _ in labels)
        fit = gv.fit_line_values(lx, labels, kind)
        if fit is None:
            raise SessionError("need at least 2 grid-line labels with values")
        ks = gv.knot_scale(fit) if len(lx) >= 2 else None
        # edges by the fitted model (not the knots), so the scale stays the global fit
        c = fit["coef"]; f = (lambda x: c[0] + c[1] * x) if fit["kind"] == "linear" else (lambda x: 10 ** (c[0] + c[1] * x))
        left, right = float(f(-0.5)), float(f(self.width - 0.5))
        fit.update(left=left, right=right, warnings=gv.check_divisions(fit))
        if apply:
            self.set_scale(round(left, 6), round(right, 6), fit["kind"], backup=sc_["backup"], wrap_side=sc_["wrap_side"])
        self.grid_fit = fit
        return fit

    # ------------------------------------------------------------------ tracing
    def _need_section(self):
        if self.pan is None:
            raise SessionError("select a section first (set_section: track or box)")

    def _attach_legend_styles(self, tkw: dict) -> None:
        """If the track header has two or more sample lines, pass them as ``legend`` (width,
        solid/dashed/dotted, colour). One sample or a missing header: leave unset so body
        clustering (or a single-curve skip) is used."""
        if self.L is None or not self.track:
            return
        try:
            from pylogdigitizer.line_styles import read_swatch_styles
            box = next((t for t in self.tracks() if t["name"] == self.track), None)
            ink = self.ink if self.ink is not None else getattr(self.L, "ink", None)
            if box is None or ink is None:
                return
            sw = read_swatch_styles(ink, box["left"], box["right"])
            if len(sw) >= 2:
                tkw["legend"] = sw
        except Exception:
            return

    def auto_trace(self, seed: tuple[float, float] | None = None, anchors_panel: list | None = None,
                   excluded: list | None = None, strokes: list | None = None, skip_empty: bool = True):
        """Trace the section. ``seed`` = (sheet_row, sheet_x) click on the curve (becomes the
        first anchor). ``anchors_panel`` = saved anchors [(sheet_row, x_panel)] to replay.
        ``skip_empty`` (default on): find depth intervals where a curve is actually drawn and
        trace each one independently, start to end. Gaps, blank stretches, and printed text /
        header / legend blocks are not traced (NaN). Never one continuous line across the
        whole section. User-edited intervals are kept until re-detect. A reference LAS is
        never used to find the intervals."""
        self._need_section()
        r0 = self.section["rows"][0]
        anc = [tuple(map(float, a)) for a in (anchors_panel or [])]
        if seed is not None:
            anc.append((float(seed[0]), float(self.sheet_to_panel(seed[0], seed[1]))))
        ppf = self.dm.px_per_ft if self.dm is not None else None
        tkw = dict(self.trace_kw)
        hybrid = bool(tkw.pop("hybrid", True))
        if hybrid:      # 0.6.0 default: the stiff trace first (hybrid_trace), then H where it is unsure
            from pylogdigitizer.hybrid_trace import stiff_trace_kw
            for k, v in stiff_trace_kw(self.curve).items():
                tkw.setdefault(k, v)
        tkw.setdefault("reseed_edge_wraps", True)
        if self._prob_map is not None and tkw.get("cost_mode", "conventional") != "conventional":
            tkw.setdefault("prob_map", self._prob_map)
        if tkw.get("use_style", True) and tkw.get("legend") is None:
            self._attach_legend_styles(tkw)
        nc = int(tkw.pop("n_curves", 1) or 1); pick = tkw.pop("pick", "auto")
        def _trace(pan, row0, **kw):
            if nc > 1:
                return ct.trace_multi(pan, row0, n_curves=nc, pick=pick, **kw)
            return ct.trace_track(pan, row0, **kw)
        if skip_empty:
            from pylogdigitizer.curve_presence import trace_skipping_gaps
            use_user = bool(self.present_intervals_user and self.present_intervals)
            panel_ivs = None
            if use_user:
                panel_ivs = [(int(round(a - r0)), int(round(b - r0))) for a, b in self.present_intervals]
            self.T = trace_skipping_gaps(_trace, self.pan, r0, px_per_ft=ppf, intervals=panel_ivs,
                                         anchors_px=anc or None, **tkw)
            if not use_user:
                self.present_intervals = [tuple(iv) for iv in (self.T.get("present_intervals") or [])]
                self.present_intervals_user = False
                pres = self.T.get("presence") or {}
                self.print_blocks = [(float(r0 + a), float(r0 + b)) for a, b in (pres.get("print_blocks") or [])]
            # user-edited intervals are kept as given; each is still traced on its own
        elif nc > 1:   # several curves in the track: trace each, keep ``pick`` (index or "auto")
            self.T = ct.trace_multi(self.pan, r0, n_curves=nc, pick=pick, px_per_ft=ppf, anchors_px=anc or None, **tkw)
            self.present_intervals = []; self.present_intervals_user = False; self.print_blocks = []
        else:
            self.T = ct.trace_track(self.pan, r0, px_per_ft=ppf, anchors_px=anc or None, **tkw)
            self.present_intervals = []; self.present_intervals_user = False; self.print_blocks = []
        if "prob_map" in self.T:
            self._prob_map = self.T["prob_map"]
        if "cost" in self.T:
            self.T["cost0"] = self.T["cost"].copy()
        self.excluded_ids = []
        self.text_boxes = []
        self.anchors = sorted(anc)
        self.excluded = []; self._spots = None
        self.strokes = [[(float(r), float(x)) for r, x in st] for st in (strokes or []) if len(st) >= 2]
        if "cost" in self.T:
            for e in excluded or []:
                self._exclude(e)
            if self.excluded or self.strokes or (self.prefer_stroke and self.anchors):
                self._rebuild_cost(); self._retrace_rows(0, len(self.T["path_padded"]) - 1)
            if seed is not None or anchors_panel:
                self.anchors = [self._snapped(a) if 0 <= a[1] < self.width else a for a in self.anchors]
        self._update_values()
        self.hybrid_stats = None
        if hybrid and nc <= 1 and "cost" in self.T:
            from pylogdigitizer.hybrid_trace import apply_hybrid
            self.hybrid_stats = apply_hybrid(self)
        if self.bridge_text and nc <= 1 and not (anc or self.strokes or self.excluded) and "cost" in self.T:
            try:
                self.bridge_text_over_curve()
            except Exception as e:             # the text join is an extra: the trace as it was stays
                self.errors["text_bridge"] = f"{type(e).__name__}: {e}"
        self.history.append("auto_trace")
        return self

    def _x_by_panel_row(self, nulls: bool = True) -> np.ndarray:
        """The trace column of every panel row (NaN where there is no trace; nulls=False: null rows count as traced)."""
        T = self.T; H = int(np.asarray(self.pan).shape[0])
        x = np.asarray(T["x"], float).copy()
        if nulls and T.get("null") is not None:
            x[np.asarray(T["null"], bool)[:len(x)]] = np.nan
        pr = np.asarray(T["rows"], float) - float(T["row0"]); out = np.full(H, np.nan); ok = np.isfinite(x)
        if ok.sum() > 1:
            i = np.arange(H); lo, hi = pr[ok].min(), pr[ok].max()
            out = np.interp(i, pr[ok], x[ok], left=np.nan, right=np.nan); out[(i < lo) | (i > hi)] = np.nan
        return out

    def bridge_text_over_curve(self, margin_rows: int = 6) -> list[dict]:
        """First automatic trace only: text over the curve (printed or handwritten, found by OCR) is not curve ink.
        Inside every accepted box only the glyph pixels are read as paper (ink that is not continuous with the curve entering
        and leaving the box); the curve's own ink stays and is traced. Where glyph and curve ink are merged, the few rows of
        contact are joined like a gap. The stored panel and cost stay as they were, so later retraces and manual edits may
        trace through the text. The joined spans (not the whole boxes) are in text_boxes."""
        from pylogdigitizer import text_over_curve as toc
        T = self.T; self.text_boxes = []
        tp = T.get("traced_panel"); ink = tp if tp is not None else self.pan
        if ink is None or not toc.available():
            return []
        x_rows = self._x_by_panel_row()
        cache = self._text_cache
        if cache is not None and cache[0] is ink:
            found = cache[1]
        else:
            found = toc.find_text_boxes(ink, x_rows); self._text_cache = (ink, found)
        boxes = toc.through_trace(found, x_rows)
        if not boxes:
            return []
        cost, r0, h = T["cost"], T["row0"], len(T["path_padded"])
        panels = [ink] + ([self.pan] if self.pan is not None and self.pan is not ink else [])
        saved = []
        fy, fx, pad = T["fy"], T["fx"], T["pad"]
        def blank(arr, sl, mask, val):
            sub = arr[sl]; saved.append((arr, sl, sub.copy()))
            if mask is None:
                arr[sl] = val
            else:
                sub[mask] = val
        def paper(a):
            return False if a.dtype == bool else (255 if a.max() > 1 else 0)
        def apply(st, mask):           # read these pixels of the box (box coordinates) as paper for the next re-trace
            import cv2
            d = st["d"]; new = mask & ~st["gone"]
            if not new.any():
                return
            st["gone"] |= new
            for pn in panels:
                blank(pn, (slice(d["r0"], d["r1"] + 1), slice(d["x0"], d["x1"] + 1)), new, paper(pn))
            ia, ib = self._dp(r0 + d["r0"]), self._dp(r0 + d["r1"])
            ja = int(max(0, self._dpx(d["x0"]))); jb = int(np.ceil(self._dpx(d["x1"])))
            big = max(fy, fx)
            nm = cv2.dilate(new.astype(np.uint8), np.ones((int(np.ceil(big)),) * 2, np.uint8)).astype(bool) if big > 1.5 else new
            pr = np.clip(((np.arange(ia, ib + 1) + 0.5) * fy).astype(int) - d["r0"], 0, new.shape[0] - 1)
            pc = np.clip(np.round((np.arange(ja, jb + 1) - pad) * fx).astype(int) - d["x0"], 0, new.shape[1] - 1)
            blank(cost, (slice(ia, ib + 1), slice(ja, jb + 1)), nm[np.ix_(pr, pc)], 1.0)
        def start(d):
            hh, ww = d["r1"] - d["r0"] + 1, d["x1"] - d["x0"] + 1
            st = dict(d=d, gone=np.zeros((hh, ww), bool), curve=None, hw=1.0, ranges=[])
            crop = np.asarray(ink[d["r0"]:d["r1"] + 1, d["x0"]:d["x1"] + 1]).astype(bool)
            ee = toc.entry_exit(d, x_rows)
            res = toc.split_glyphs(crop, *ee) if ee else None
            if res is None:            # the curve's ink cannot be found in the box: the whole box is joined
                apply(st, np.ones((hh, ww), bool)); st["ranges"] = [(0, hh - 1)]
            else:
                st["curve"], st["hw"] = res[1], res[2]; apply(st, res[0])
            return st
        try:
            for g in toc.row_groups(boxes, int(2 * margin_rows * T["fy"])):
                base = self.T; w0 = None if base.get("wrapped") is None else np.array(base["wrapped"], bool)
                a = self._dp(r0 + min(d["r0"] for d in g)); b = self._dp(r0 + max(d["r1"] for d in g))
                old = base["path_padded"]; cap = min(b + 300, h - 1)
                def retrace():
                    # the old path left the curve inside the text and needs some rows to get back: re-trace on with a free end
                    # until the new path meets the old one (8 rows together), keep the old path from there on
                    P = self._span_path(old.copy(), max(a - margin_rows, 0), cap, pin_end=False)
                    tail = (P[b + 1:cap + 1] == old[b + 1:cap + 1]).astype(int)
                    same = np.flatnonzero(np.convolve(tail, np.ones(8, int), "valid") == 8) if len(tail) >= 8 else []
                    hi = b + 1 + int(same[0]) if len(same) else cap
                    P[hi + 1:] = old[hi + 1:]
                    self._set_path(P); self.T["cost"] = cost
                    self._keep_outside(base, a, hi)
                    T2 = self.T; rows = np.asarray(T2["rows"], float)
                    dpk = np.clip(np.round((rows - T2["row0"]) / T2["fy"] - 0.5).astype(int), 0, h - 1)
                    m = (dpk >= a) & (dpk <= hi)     # the bridge is a join, not a gap: these rows keep their earlier null state
                    if base.get("null") is not None and T2.get("null") is not None and len(base["null"]) == len(T2["null"]):
                        nul = np.asarray(T2["null"], bool).copy(); nul[m] = np.asarray(base["null"], bool)[m]; T2["null"] = nul
                    return dpk
                states = [start(d) for d in g]
                dpk = retrace()
                if any(st["curve"] is not None for st in states):     # glyph ink stuck to the curve: join those rows, drop the rest
                    xr = self._x_by_panel_row(nulls=False); more = False
                    for st in states:
                        if st["curve"] is None:
                            continue
                        d = st["d"]
                        gl, rg = toc.spurs(st["curve"], xr[d["r0"]:d["r1"] + 1] - d["x0"], st["hw"])
                        if gl is None:
                            continue
                        st["ranges"] = rg; full = gl.copy()
                        for ra, rb in rg:
                            full[ra:rb + 1, :] = True
                        apply(st, full); more = more or bool((full & ~st["gone"]).any()) or bool(full.any())
                    if more:
                        self.T = base
                        if w0 is not None:
                            base["wrapped"] = w0.copy()
                        dpk = retrace()
                T2 = self.T; n = len(dpk)
                br = np.zeros(n, bool) if T2.get("text_bridged") is None else np.asarray(T2["text_bridged"], bool).copy()
                oi = None if T2.get("on_ink") is None or len(T2["on_ink"]) != n else np.asarray(T2["on_ink"], bool).copy()
                for st in states:
                    d = st["d"]
                    for ra, rb in st["ranges"]:      # read as joined, never as off the ink (apply_off_ink_null keeps bridged rows)
                        sel = (dpk >= self._dp(r0 + d["r0"] + ra)) & (dpk <= self._dp(r0 + d["r0"] + rb))
                        br[sel] = True
                        if oi is not None:
                            oi[sel] = True
                        cols = np.flatnonzero(st["curve"][ra:rb + 1].any(0)) if st["curve"] is not None else []
                        xa, xb = (d["x0"] + int(cols[0]) - 2, d["x0"] + int(cols[-1]) + 2) if len(cols) else (d["x0"], d["x1"])
                        self.text_boxes.append(dict(r0=d["r0"] + ra, r1=d["r0"] + rb, x0=max(d["x0"], xa), x1=min(d["x1"], xb), conf=d["conf"]))
                T2["text_bridged"] = br
                if oi is not None:
                    T2["on_ink"] = oi
                self._update_values(recheck=False)
        finally:
            for arr, sl, crop in reversed(saved):
                arr[sl] = crop
            if self.T is not None:
                self.T["cost"] = cost
        self.T.pop("_hatch_rows", None); self._update_values(recheck=False)       # read again on the unblanked panel
        return self.text_boxes

    def _clip_sheet_intervals(self, intervals) -> list[tuple[float, float]]:
        r0, r1 = (float(v) for v in self.section["rows"])
        out = []
        for iv in intervals or []:
            a, b = float(iv[0]), float(iv[1])
            if b < a:
                a, b = b, a
            a, b = max(r0, a), min(r1, b)
            if b - a >= 8:
                out.append((a, b))
        out.sort()
        merged = []
        for a, b in out:
            # overlap is merged; two bands that only meet at an endpoint (a split) stay split
            if merged and a < merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        return merged

    def set_present_intervals(self, intervals, *, user: bool = True, retrace: bool = True):
        """Replace the present depth bands (sheet rows) and, by default, retrace each one
        independently. ``user=True`` keeps these bands on later retraces until re-detect."""
        self._need_section()
        self.present_intervals = self._clip_sheet_intervals(intervals)
        self.present_intervals_user = bool(user)
        if retrace:
            return self.auto_trace(anchors_panel=self.anchors or None, excluded=self.excluded or None,
                                   strokes=self.strokes or None)
        if self.T is not None:
            self._null_outside_present(); self._update_values()
        return self

    def split_present_interval(self, row, retrace: bool = True):
        """Split the present band that contains ``row`` at that sheet row."""
        row = float(row)
        nxt = []
        for a, b in self.present_intervals:
            if a < row < b and (row - a) >= 8 and (b - row) >= 8:
                nxt.extend([(a, row), (row, b)])
            else:
                nxt.append((a, b))
        return self.set_present_intervals(nxt, user=True, retrace=retrace)

    def merge_present_at(self, row, retrace: bool = True):
        """Merge the two present bands on either side of a gap that contains ``row``."""
        row = float(row)
        ivs = list(self.present_intervals)
        for i in range(len(ivs) - 1):
            if ivs[i][1] <= row <= ivs[i + 1][0]:
                nxt = ivs[:i] + [(ivs[i][0], ivs[i + 1][1])] + ivs[i + 2:]
                return self.set_present_intervals(nxt, user=True, retrace=retrace)
        return self

    def punch_present_gap(self, row0, row1, retrace: bool = True):
        """Mark sheet rows ``row0..row1`` as no-curve (a gap) and retrace the remaining bands."""
        a, b = sorted((float(row0), float(row1)))
        nxt = []
        # the marked stretch is inclusive: its endpoints are in the gap, not in a band
        eps = 0.51
        for p0, p1 in self.present_intervals:
            if b < p0 or a > p1:
                nxt.append((p0, p1)); continue
            if p0 < a:
                nxt.append((p0, a - eps))
            if b < p1:
                nxt.append((b + eps, p1))
        return self.set_present_intervals(nxt, user=True, retrace=retrace)

    def redetect_present_intervals(self):
        """Clear user band edits, detect present intervals from the scan again, and retrace."""
        self.present_intervals_user = False
        self.present_intervals = []
        return self.auto_trace(anchors_panel=self.anchors or None, excluded=self.excluded or None,
                               strokes=self.strokes or None)

    def _dp(self, sheet_row) -> int:
        T = self.T
        return int(np.clip(round((sheet_row - T["row0"]) / T["fy"] - 0.5), 0, len(T["path_padded"]) - 1))

    def _dpx(self, x_panel) -> float:
        """Panel column -> padded DP column; beyond the track edges = the virtual off-scale columns
        (an anchor there tells the tracer the curve has left the track, i.e. wraps)."""
        T = self.T; ncol = T["cost"].shape[1]
        if T["pad"] and x_panel < 0:
            return 0.0
        if T["pad"] and x_panel >= self.width:
            return float(ncol - 1)
        return float(np.clip(x_panel / T["fx"] + T["pad"], 0, ncol - 1))

    def _snapped(self, a, radius_px: int = 8):
        """Move an anchor's x to the nearest curve-ink column within ``radius_px`` (same DP row)."""
        k = self._dp(a[0]); C = self.T["cost"]; x = self._dpx(a[1])
        L = self.T["labels"]
        c = ((C[max(0, k - 3):k + 4] == 0.0) | (L[max(0, k - 3):k + 4] > 0)).any(axis=0)    # +-3 DP rows: clicks on a grid-line row still snap
        rad = max(1, radius_px // self.T["fx"]); lo, hi = int(max(0, x - rad)), int(min(len(c) - 1, x + rad))
        z = np.flatnonzero(c[lo:hi + 1])
        if len(z):
            xb = lo + z[np.argmin(np.abs(lo + z - x))]
            return (a[0], float((xb - self.T["pad"]) * self.T["fx"] + self.T["fx"] / 2))
        return (float(a[0]), float(a[1]))

    def add_anchor(self, row: float, x: float, snap: bool = True, window_ft: float = 150.0, panel_x: bool = False):
        """Click on the curve at sheet (row, x): pin the trace there and re-trace locally.
        ``panel_x``: x is already a panel column. Returns the stored (sheet_row, x_panel)."""
        if self.T is None:
            self.auto_trace()
        xp = float(x) if panel_x else float(self.sheet_to_panel(row, x))
        lim = 0.15 * self.width
        if not (-lim <= xp <= self.width + lim):
            raise SessionError(f"anchor x {x:.0f} is outside the section (click within the track; just outside an "
                               "edge = curve off-scale/wrapped there)")
        off = xp < 0 or xp >= self.width
        a = self._snapped((float(row), xp)) if snap and not off else (float(row), xp)
        self.anchors = sorted([b for b in self.anchors if abs(b[0] - a[0]) > self.T["fy"]] + [a])
        self.anchor_window_ft[a] = float(window_ft)
        if self.prefer_stroke:
            self._rebuild_cost()
        self._retrace_around(a[0], window_ft)
        self.history.append("anchor")
        return a

    def _window_rows(self, sheet_row: float, window_ft: float) -> tuple[int, int]:
        T = self.T; h = len(T["path_padded"]); k = self._dp(sheet_row)
        ppf = self.dm.px_per_ft if self.dm is not None else 10.0
        win = max(4, int(window_ft * ppf / T["fy"]))     # the anchor's own effect range (a few DP rows at least)
        ka = [self._dp(r) for r, _ in self.anchors]
        prev = [q for q in ka if q < k]; nxt = [q for q in ka if q > k]
        return max(prev[-1] if prev else 0, k - win, 0), min(nxt[0] if nxt else h - 1, k + win, h - 1)

    def _rebuild_cost(self):
        """cost = original cost, minus excluded strokes, with "follow the clicked stroke": within each
        anchor's re-trace window, curve ink that is NOT the anchored stroke costs ``other_ink_cost``
        (a click on a curve means "this stroke is the curve")."""
        T = self.T; c = T["cost0"].copy(); lab = T["labels"]
        for lid in self.excluded_ids:
            c[lab == lid] = 1.0
        if self.prefer_stroke:
            for r, x in self.anchors:
                k = self._dp(r); xi = int(round(self._dpx(x)))
                lo, hi = max(0, xi - 2), min(lab.shape[1], xi + 3)
                ids = lab[max(0, k - 4):k + 5, lo:hi].ravel(); ids = ids[ids > 0]
                if not len(ids):
                    continue
                lid = np.bincount(ids).argmax()
                a, b = self._window_rows(r, self.anchor_window_ft.get((r, x), 150.0))
                sl = c[a:b + 1]; ls = lab[a:b + 1]
                has_lid = (ls == lid).any(axis=1)[:, None]
                sl[(ls > 0) & (ls == lid)] = 0.0
                sl[has_lid & (ls > 0) & (ls != lid) & (sl < self.other_ink_cost)] = self.other_ink_cost
        for st in self.strokes:
            k0, k1, pen = self._stroke_penalty(st)
            c[k0:k1 + 1] += pen
        T["cost"] = c

    def _stroke_penalty(self, st):
        """Guide stroke -> (k0, k1, penalty[k0:k1+1, ncol]): 0 within ``stroke_radius_px`` of the stroke,
        rising to ``stroke_weight`` 3 radii further out (the tracer stays close to the stroke there)."""
        T = self.T; pts = sorted((self._dp(r), self._dpx(x)) for r, x in st)
        ks = np.array([p[0] for p in pts], float); xs = np.array([p[1] for p in pts], float)
        k0, k1 = int(ks[0]), int(ks[-1]); rows = np.arange(k0, k1 + 1)
        xi = np.interp(rows, ks, xs); cols = np.arange(T["cost0"].shape[1])
        d = np.abs(cols[None, :] - xi[:, None]) * T["fx"]
        r = self.stroke_radius_px
        return k0, k1, np.clip((d - r) / (3 * r), 0, 1) * self.stroke_weight

    def remove_anchor(self, index: int, window_ft: float = 150.0):
        a = self.anchors.pop(index)
        if self.prefer_stroke:
            self._rebuild_cost()
        self._retrace_around(a[0], window_ft); self.history.append("remove_anchor")
        return a

    def clear_anchors(self):
        """Remove all anchors and exclusions; fresh trace reusing cached section cost."""
        self.anchors = []; self.excluded = []; self.excluded_ids = []
        if self.T is None:
            return self.auto_trace()
        self._rebuild_cost()
        self._retrace_rows(0, len(self.T["path_padded"]) - 1)
        self.history.append("clear_anchors")
        return self

    def set_cost_mode(self, cost_mode: str = "conventional", ml_model=None,
                      ml_weight: float | None = None, caliper_weight: float | None = None):
        """Switch between 'conventional', 'ml', and 'blend' cost maps in-place and re-trace."""
        self.trace_kw["cost_mode"] = cost_mode
        if ml_model is not None:
            self.trace_kw["ml_model"] = ml_model
        if ml_weight is not None:
            self.trace_kw["ml_weight"] = float(ml_weight)
        if caliper_weight is not None:
            self.trace_kw["caliper_weight"] = float(caliper_weight)
        if self.T is None or "cost_conv" not in self.T:
            return self.auto_trace(anchors_panel=self.anchors or None, excluded=self.excluded or None)
        cost_conv = self.T["cost_conv"]
        fy, fx = self.T["fy"], self.T["fx"]
        if self._prob_map is None:
            cost_mode = ct.ml_fallback(cost_mode, self.trace_kw.get("ml_model"))
        if cost_mode == "conventional":
            cost_base = cost_conv.copy()
        else:
            import cv2
            from pylogdigitizer import ml_models
            H_dp, W_dp = cost_conv.shape
            if self._prob_map is None or self.T.get("_v61") is None:
                resolved_model = ct._resolve_default_ml_model(self.trace_kw.get("ml_model"))
                if fy < 3 and H_dp >= 24:
                    k_ml = max(1, 3 // fy)
                    h3 = H_dp // k_ml
                    cost3 = cost_conv[: h3 * k_ml].reshape(h3, k_ml, W_dp).min(axis=1)
                    feat3 = ml_models.extract_track_features(self.pan, cost3, fy=fy * k_ml, fx=fx)
                    prob3 = ml_models.predict_track_probabilities(
                        self.pan, cost3, model=resolved_model, fy=fy * k_ml, fx=fx, feat=feat3
                    )
                    self._prob_map = cv2.resize(prob3, (W_dp, H_dp), interpolation=cv2.INTER_LINEAR)
                    self.T["_v61"] = cv2.resize(feat3[2], (W_dp, H_dp), interpolation=cv2.INTER_LINEAR)
                    self.T["_rel_x"] = np.broadcast_to(np.linspace(0.0, 1.0, W_dp, dtype=np.float32)[None, :], (H_dp, W_dp))
                else:
                    feat = ml_models.extract_track_features(self.pan, cost_conv, fy=fy, fx=fx)
                    self._prob_map = ml_models.predict_track_probabilities(
                        self.pan, cost_conv, model=resolved_model, fy=fy, fx=fx, feat=feat
                    )
                    self.T["_v61"], self.T["_rel_x"] = feat[2], feat[6]
            self.T["prob_map"] = self._prob_map
            cost_base = ct.build_ml_cost(
                cost_conv,
                self._prob_map,
                v61=self.T["_v61"],
                rel_x=self.T["_rel_x"],
                mode=cost_mode,
                ml_weight=float(self.trace_kw.get("ml_weight", 0.15)),
                caliper_weight=float(self.trace_kw.get("caliper_weight", 0.55)),
            )
        pad = self.T["pad"]
        self.T["cost0"] = np.pad(cost_base, ((0, 0), (1, 1)), constant_values=0.8) if pad else cost_base
        self.T["cost_mode"] = cost_mode
        self.T["params"]["cost_mode"] = cost_mode
        self._rebuild_cost()
        self._retrace_rows(0, len(self.T["path_padded"]) - 1)
        if self._prob_map is not None:
            p_along = self._prob_map[np.arange(len(self.T["path"])), self.T["path"]]
            self.T["ml_conf"] = np.clip(np.convolve(p_along, np.ones(15) / 15.0, mode="same"), 0.0, 1.0)
        self.history.append(f"cost_mode:{cost_mode}")
        return self

    def retrace_all(self):
        """Re-trace each present interval independently with the current anchors and exclusions.

        Gaps and printed-text blocks stay untraced (NaN). If the stitched trace has no cost map
        yet, this falls back to :meth:`auto_trace` (still per interval, never one line across
        the whole section).
        """
        if self.T is None or "path_padded" not in self.T or "cost" not in self.T or "params" not in self.T:
            return self.auto_trace(anchors_panel=self.anchors or None, excluded=self.excluded or None,
                                   strokes=self.strokes or None)
        self._retrace_rows(0, len(self.T["path_padded"]) - 1); self.history.append("retrace_all")

    def exclude_stroke(self, row: float, x: float, panel_x: bool = False, radius_px: int = 10):
        """"Not this curve": click on a stroke the trace wrongly follows (another curve, grid,
        annotation). That whole connected stroke is made unattractive (paper cost) and the rows it
        spans are re-traced (anchors respected). Returns the stroke's sheet-row extent or None."""
        if self.T is None:
            self.auto_trace()
        xp = float(x) if panel_x else float(self.sheet_to_panel(row, x))
        ext = self._exclude((float(row), xp), radius_px)
        if ext is None:
            raise SessionError("no curve stroke under the click (click on the ink of the wrong curve)")
        k0, k1 = ext; h = len(self.T["path_padded"])
        self._retrace_rows(max(0, k0 - 5), min(h - 1, k1 + 5)); self.history.append("exclude")
        return float(self.T["rows"][k0]), float(self.T["rows"][k1])

    def _exclude(self, e, radius_px: int = 10):
        T = self.T; k = self._dp(e[0]); x = self._dpx(e[1]); lab = T["labels"][k]
        rad = max(1, radius_px // T["fx"]); lo, hi = int(max(0, x - rad)), int(min(len(lab) - 1, x + rad))
        z = np.flatnonzero(lab[lo:hi + 1] > 0)
        if not len(z):
            return None
        lid = int(lab[lo + z[np.argmin(np.abs(lo + z - x))]])
        m = T["labels"] == lid
        self.excluded.append((float(e[0]), float(e[1]))); self.excluded_ids.append(lid)
        self._rebuild_cost()
        rr = np.flatnonzero(m.any(axis=1))
        return int(rr[0]), int(rr[-1])

    def remove_exclusions(self):
        """Undo all "not this curve" clicks (restores the cost) and re-trace globally."""
        if self.T is not None:
            self.excluded = []; self.excluded_ids = []; self._rebuild_cost(); self.retrace_all()

    def _retrace_around(self, sheet_row: float, window_ft: float):
        self._retrace_rows(*self._window_rows(sheet_row, window_ft))

    def _uses_present_bands(self) -> bool:
        """True when this trace was built per present interval (or the user edited the bands)."""
        return bool(self.present_intervals or self.present_intervals_user or (self.T or {}).get("_presence_stitched"))

    def _present_dp_ranges(self):
        """DP-row ranges of the present intervals, or the whole path if presence is not in use."""
        h = len(self.T["path_padded"])
        if not self._uses_present_bands():
            return [(0, h - 1)]
        if not self.present_intervals:
            return []
        rows = np.asarray(self.T["rows"], float)
        out = []
        for a, b in self.present_intervals:
            i0 = int(np.searchsorted(rows, a, side="left"))
            i1 = int(np.searchsorted(rows, b, side="right")) - 1
            if i1 >= i0:
                out.append((i0, i1))
        return out

    def _null_outside_present(self):
        """Force every gap / print-block sample to NaN; those rows are not a trace."""
        if self.T is None or not self._uses_present_bands():
            return
        rows = np.asarray(self.T["rows"], float)
        keep = np.zeros(len(rows), bool)
        for a, b in self.present_intervals:
            keep |= (rows >= a) & (rows <= b)
        if self.T.get("null") is None:
            # finish_trace does not set null: present rows stay valid, gaps stay empty
            null = ~keep
        else:
            null = np.asarray(self.T["null"], bool).copy()
            null[~keep] = True
        self.T["null"] = null
        x = np.asarray(self.T["x"], float).copy(); x[~keep] = np.nan; self.T["x"] = x
        if self.T.get("x_unwrapped") is not None:
            xu = np.asarray(self.T["x_unwrapped"], float).copy(); xu[~keep] = np.nan; self.T["x_unwrapped"] = xu

    def _retrace_rows(self, a: int, b: int):
        """Re-run the DP tracer on DP rows a..b, split at present-interval boundaries.

        Each present interval is traced on its own. The window ends are pinned to the current
        path (unless at the section ends) so nothing outside the window moves. Gaps stay null.
        """
        ranges = []
        for ia, ib in self._present_dp_ranges():
            aa, bb = max(int(a), ia), min(int(b), ib)
            if bb >= aa:
                ranges.append((aa, bb))
        if not ranges:
            self._null_outside_present(); self._update_values()
            return
        for aa, bb in ranges:
            self._retrace_row_span(aa, bb)
        self._null_outside_present()
        self._update_values()

    def _retrace_row_span(self, a: int, b: int, trace_fn=None):
        """Re-run the DP tracer on one contiguous DP-row span."""
        base = self.T
        P = self._span_path(self.T["path_padded"].copy(), a, b, trace_fn)
        self._set_path(P)
        self._keep_outside(base, a, b)
        T = self.T
        if T.get("text_bridged") is not None:       # an edit may trace through text: the rows it re-traces are read on the ink again
            rows = np.asarray(T["rows"], float); h = len(T["path_padded"])
            dpk = np.clip(np.round((rows - T["row0"]) / T["fy"] - 0.5).astype(int), 0, h - 1)
            T["text_bridged"] = np.asarray(T["text_bridged"], bool) & ~((dpk >= a) & (dpk <= b))
        self.last_retrace = dict(dp_rows=(int(a), int(b)), sheet_rows=(float(T["rows"][a]), float(T["rows"][b])))

    def _keep_outside(self, base, a: int, b: int):
        """After a local re-trace of DP rows a..b: every row outside them keeps its earlier trace
        (a fix changes only its own effect range; the rest, hybrid splices included, stays as it was)."""
        T = self.T; h = len(base.get("path_padded", ())); n = len(base.get("rows", ()))
        if not n or len(T.get("rows", ())) != n or len(T.get("path_padded", ())) != h:
            return
        rows = np.asarray(T["rows"], float)
        dpk = np.clip(np.round((rows - T["row0"]) / T["fy"] - 0.5).astype(int), 0, h - 1)
        out_n = (dpk < a) | (dpk > b)
        out_h = np.ones(h, bool); out_h[max(0, a):b + 1] = False
        for k, v in list(T.items()):
            old = base.get(k)
            if not isinstance(v, np.ndarray) or v.ndim != 1 or not isinstance(old, np.ndarray) or old.shape != v.shape:
                continue
            m = out_n if len(v) == n else (out_h if len(v) == h else None)
            if m is None or k == "path_padded" and len(v) != h:
                continue
            v = v.copy(); v[m] = old[m]; T[k] = v
        self._update_values(recheck=False)

    def retrace_spans(self, spans, trace_fn=None):
        """Re-trace several DP-row spans (ends pinned to the current path) and rebuild the trace once.
        ``trace_fn``: the DP to use (default ``curve_tracing.trace``)."""
        P = self.T["path_padded"].copy()
        for a, b in spans:
            P = self._span_path(P, int(a), int(b), trace_fn)
        self._set_path(P)
        self._null_outside_present(); self._update_values()

    def _span_path(self, P, a: int, b: int, trace_fn=None, pin_end: bool = True):
        """The path P with DP rows a..b re-traced (anchors and drawn-fix ends are hard waypoints; the end row is
        pinned to the current path unless pin_end is False)."""
        T = self.T; h = len(P)
        ends = [p for st in self.strokes for p in (st[0], st[-1])]    # drawn fixes: the path joins their ends
        cons = [(self._dp(r) - a, self._dpx(x)) for r, x in ends + list(self.anchors) if a <= self._dp(r) <= b]
        if a > 0 and not any(c[0] == 0 for c in cons):
            cons.append((0, float(P[a])))
        if pin_end and b < h - 1 and not any(c[0] == b - a for c in cons):
            cons.append((b - a, float(P[b])))
        p = T["params"]
        labs = T["labels"][a:b + 1] if T.get("labels") is not None else None
        sub = (trace_fn or ct.trace)(T["cost"][a:b + 1], max_step=p["max_step"], smooth=p["smooth"], seg_weight=p["seg_weight"],
                       anchors=cons, anchor_tol=1, labels=labs, switch_cost=p["switch_cost"], use=p["use"],
                       paper_jump=p.get("paper_jump", 0.0), paper_free=p.get("paper_free", 0))
        if T.get("wrapped") is not None:     # rows the re-trace moved are read on the main scale again
            T["wrapped"] = np.array(T["wrapped"], bool); T["wrapped"][a:b + 1] &= np.asarray(sub) == P[a:b + 1]
        P[a:b + 1] = sub
        return P

    def _set_path(self, P):
        T = self.T
        p = T["params"]
        keep = {}                     # drawn fixes replace their rows (the later one wins), then pins set x, ink or not
        for st in self.strokes:
            keep.update({self._dp(r): float(x) for r, x in st})
        keep.update({self._dp(r): float(x) for r, x in self.anchors})
        keep = keep or None
        N = ct.finish_trace(T["cost"], P, T["row0"], T["fy"], T["fx"], T["pad"], p["edge_frac"],
                            centreline=p.get("centreline", True), line_neutral=p.get("line_neutral", 0.85),
                            min_cost_centre=p.get("min_cost_centre", True), keep=keep)
        if p.get("refine") and T.get("traced_panel") is not None:   # same 1-px last pass as the auto trace
            N = ct.refine_trace(N, T["traced_panel"], p.get("px_per_ft"), T.get("grid_cols", ()),
                                raw=self.pan)
            for k, xv in (keep or {}).items():                         # pins and drawn fixes stay exact
                if 0 <= k < len(N["x"]):
                    N["x"][k] = xv; N["null"][k] = False
        for k_extra in ("prob_map", "ml_conf", "cost_conv", "cost_mode", "_v61", "_rel_x", "_hatch_rows", "_hatch_rows_key", "wrapped",
                        "traced_panel", "depth_line_rows", "grid_cols", "presence", "present_intervals", "_presence_stitched", "text_bridged"):
            if k_extra in T:
                N[k_extra] = T[k_extra]
        N.update(labels=T["labels"], params=T["params"], cost0=T.get("cost0", T["cost"])); self.T = N
        self._update_values()

    def _update_values(self, recheck: bool = True):
        """Values from the trace. recheck=False: read the trace as it is (no edge-wrap reseed, no off-ink null pass)."""
        s = self.scale
        p = (self.T or {}).get("params") or {}
        wrap = p.get("wrap") if p.get("wrap") in ("right", "left") else (s.get("wrap_side") if s else None)
        flag = p["reseed_edge_wraps"] if "reseed_edge_wraps" in p else self.trace_kw.get("reseed_edge_wraps", True)
        if (recheck and flag and wrap in ("right", "left")
                and self.T is not None and self.T.get("wrapped") is not None and self.pan is not None):
            ppf = self.dm.px_per_ft if self.dm is not None else p.get("px_per_ft")
            self.T = ct.reseed_opposite_edge_wraps(self.T, self.pan, wrap, px_per_ft=ppf)
        if self.T.get("wrapped") is not None:     # the user's "no, it does not wrap here" answers
            rows = self.T["rows"]; m = np.zeros(len(rows), bool)
            for r0, r1 in self.main_intervals:
                m |= (rows >= r0) & (rows <= r1)
            self.T["wrapped"] = np.asarray(self.T["wrapped"], bool) & ~m
        from pylogdigitizer.curve_tracing import apply_off_ink_null
        tb = self.T.get("text_bridged")
        if tb is not None:                        # rows joined across text are read as joined, not as off the ink
            n = len(self.T["x"]); br = np.zeros(n, bool) if self.T.get("bridged") is None else np.asarray(self.T["bridged"], bool)[:n].copy()
            br[:len(tb)] |= np.asarray(tb, bool)[:n]; self.T["bridged"] = br
        if recheck:
            apply_off_ink_null(self.T)
        self.values, self.wraps = wf.trace_to_values(self.pan, self.T, self.width, (s["left"], s["right"]), s["type"],
                                                     s["backup"], s["wrap_side"], s["use_hatch"],
                                                     wrap_tol_div=self.trace_kw.get("wrap_tol_div"))
        if self.backup_intervals and s["backup"]:
            mk = sc.log_scale if s["type"] == "log" else sc.linear_scale
            bm = mk(0, self.width, *s["backup"]); rows = self.T["rows"]; v = np.array(self.values, float)
            for r0, r1 in self.backup_intervals:
                m = (rows >= r0) & (rows <= r1) & ~(self.T["off_left"] | self.T["off_right"])
                v[m] = bm(self.T["x"][m])
            self.values = v
        if self.T.get("null") is not None:          # "no curve here" stretches of the trace: null
            self.values = np.where(self.T["null"], np.nan, np.asarray(self.values, float))
        if self.hidden_intervals:
            rows = self.T["rows"]; v = np.array(self.values, float)
            for r0, r1 in self.hidden_intervals:
                v[(rows >= r0) & (rows <= r1)] = np.nan
            self.values = v
        if self.marks:
            self._apply_marks()

    MARKS = ("wrapped_right", "wrapped_left", "no_curve")

    def mark_rows(self, row0: float, row1: float, kind: str):
        """Mark sheet rows row0..row1 by hand: "wrapped_right" (the curve went past the right edge and
        is drawn back from the left: one scale width is added), "wrapped_left" (past the left edge:
        one width subtracted) or "no_curve" (no curve here: null). Where the trace was parked
        off-scale in a wrapped stretch it is put back on the ink first. Later marks win."""
        if kind not in self.MARKS:
            raise SessionError(f"mark must be one of {', '.join(self.MARKS)}")
        a, b = sorted((float(row0), float(row1)))
        self.marks = self.marks + [[a, b, kind]]
        if self.T is not None:
            self._update_values()
        self.history.append("mark_" + kind)

    def clear_marks(self):
        self.marks = []
        if self.T is not None:
            self._update_values()

    def _apply_marks(self):
        """Values of the marked rows: one scale width further out (wrapped) or null (no curve)."""
        T = self.T; s = self.scale; rows = np.asarray(T["rows"], float); W = self.width
        v = np.array(self.values, float); x = np.asarray(T["x"], float)
        mk = sc.log_scale if s["type"] == "log" else sc.linear_scale
        main = mk(0, W, s["left"], s["right"])
        auto = np.asarray(T["wrapped"], bool) if T.get("wrapped") is not None else np.zeros(len(rows), bool)
        clean = T.get("traced_panel")
        for a, b, kind in self.marks:
            m = (rows >= a) & (rows <= b)
            if kind == "no_curve":
                v[m] = np.nan
                continue
            sgn = 1.0 if kind == "wrapped_right" else -1.0
            if clean is not None:                     # parked rows: back onto the ink (continuous line)
                x = self._reread_parked(np.flatnonzero(m), np.asarray(clean, bool), sgn)
            m &= ~auto                                # the tracer already read these on the backup scale
            base = main(x[m])
            if s["type"] == "log":
                v[m] = base * (s["right"] / s["left"]) ** sgn
            else:
                v[m] = base + sgn * (s["right"] - s["left"])
        self.values = v

    def _reread_parked(self, ks, clean, sgn, max_jump: float = 0.4):
        T = self.T; x = np.array(T["x"], float); W = clean.shape[1]          # copies: undo keeps the old ones
        offl, offr = np.array(T["off_left"], bool), np.array(T["off_right"], bool)
        if not len(ks):
            return x
        prev = x[ks[0] - 1] if ks[0] > 0 else x[ks[0]]
        for k in ks:
            if not (offl[k] or offr[k]):
                prev = x[k] + sgn * W; continue          # inside the marked stretch: wrapped
            r = int(np.clip(T["rows"][k] - T["row0"], 0, len(clean) - 1)); row = clean[r]
            d = np.diff(np.r_[0, row.astype(np.int8), 0]); c = (np.flatnonzero(d == 1) + np.flatnonzero(d == -1)) / 2.0
            if not len(c):
                continue
            u = c + sgn * W                              # the wrapped pieces, one width further out
            j = int(np.argmin(np.abs(u - prev)))
            if abs(u[j] - prev) <= max_jump * W:
                x[k] = c[j]; offl[k] = offr[k] = False; prev = u[j]
        T["x"], T["off_left"], T["off_right"] = x, offl, offr
        return x

    def set_backup_interval(self, row0: float, row1: float):
        """Mark sheet rows row0..row1 as "curve drawn on the backup scale here" (the curve wrapped and
        re-entered the track; automatic wrap detection missed it). Needs a backup scale."""
        if not self.scale["backup"]:
            raise SessionError("set a backup scale first (scale panel)")
        a, b = sorted((float(row0), float(row1)))
        self.backup_intervals = sorted(self.backup_intervals + [(a, b)])
        if self.T is not None:
            self._update_values()
        self.history.append("backup_interval")

    def clear_backup_intervals(self):
        self.backup_intervals = []
        if self.T is not None:
            self._update_values()

    def set_hidden_interval(self, row0: float, row1: float):
        """Mark sheet rows row0..row1 as "this curve's ink is hidden under another curve here" (from
        :func:`pylogdigitizer.line_styles.route_hidden_along_trace`, or by hand). The trace may still run
        through them so it stays connected, but their values are null in :meth:`result` and the LAS, and
        Trace and fix lists each one as a tricky spot."""
        a, b = sorted((float(row0), float(row1)))
        self.hidden_intervals = sorted(self.hidden_intervals + [(a, b)])
        self._spots = None
        if self.T is not None:
            self._update_values()
        self.history.append("hidden_interval")

    def clear_hidden_intervals(self):
        self.hidden_intervals = []; self._spots = None
        if self.T is not None:
            self._update_values()

    # ------------------------------------------------------------------ guided fixing
    # Every user edit (pin, move, stroke, answer) goes through _edit: an undo snapshot is kept and the
    # change it made to the trace is logged (progress() turns that into "more clicks still help?").
    GUIDED_ACTIONS = ("pin", "unpin", "move", "stroke", "unstroke", "answer", "circle", "node")

    def _state(self) -> dict:
        return dict(anchors=list(self.anchors), anchor_window_ft=dict(self.anchor_window_ft), excluded=list(self.excluded),
                    excluded_ids=list(self.excluded_ids), strokes=[list(s) for s in self.strokes],
                    decisions=[dict(d) for d in self.decisions], backup_intervals=list(self.backup_intervals),
                    hidden_intervals=list(self.hidden_intervals), main_intervals=list(self.main_intervals),
                    marks=[list(m) for m in self.marks], wrapped=None if self.T.get("wrapped") is None else np.array(self.T["wrapped"], bool), path=self.T["path_padded"].copy(), n_log=len(self.change_log), circles=list(getattr(self, "circles", [])),
                    nodes=list(getattr(self, "nodes", [])))

    def _edit(self, label: str, fn):
        if self.T is None:
            self.auto_trace()
        snap = self._state(); x0 = np.asarray(self.T["x"], float).copy()
        try:
            out = fn()
        except Exception:
            self._restore(snap)
            raise
        self._undo.append((label, snap)); self._spots = None
        self._log_change(label, x0)
        return out

    def _restore(self, snap: dict):
        for k in ("anchors", "anchor_window_ft", "excluded", "excluded_ids", "strokes", "decisions", "backup_intervals"):
            setattr(self, k, snap[k])
        self.hidden_intervals = list(snap.get("hidden_intervals", []))
        self.main_intervals = list(snap.get("main_intervals", []))
        self.marks = [list(m) for m in snap.get("marks", [])]
        if snap.get("wrapped") is not None:
            self.T["wrapped"] = snap["wrapped"].copy()
        self.circles = list(snap.get("circles", [])); self.nodes = list(snap.get("nodes", []))
        del self.change_log[snap["n_log"]:]
        self._rebuild_cost(); self._set_path(snap["path"]); self._spots = None

    def undo(self) -> str | None:
        """Undo the last guided edit (pin, move, stroke, answer). Returns its label or None."""
        if not self._undo:
            return None
        label, snap = self._undo.pop()
        self._restore(snap); self.history.append("undo")
        return label

    def _section_ft(self) -> float:
        ppf = self.dm.px_per_ft if self.dm is not None else 10.0
        return float(len(self.T["x"]) * self.T["fy"] / ppf)

    def _log_change(self, label: str, x0) -> dict:
        x1 = np.asarray(self.T["x"], float); d = np.abs(x1 - x0); d[~np.isfinite(d)] = 0.0
        moved = d > max(3.0, 2.0 * float(self.T.get("fx", 1)))   # ignore one-column jitter along the ink
        ppf = self.dm.px_per_ft if self.dm is not None else 10.0
        e = dict(action=label, changed_ft=round(float(moved.sum() * self.T["fy"] / ppf), 1),
                 changed_frac=round(float(moved.mean()), 4), max_px=round(float(d.max()), 1),
                 mean_px=round(float(d[moved].mean()) if moved.any() else 0.0, 1))
        self.change_log.append(e)
        return e

    def progress(self) -> dict:
        """How much the last click changed the trace, and whether further clicks still help
        (settled = the last two edits each moved <= max(5 ft, 0.5 % of the section))."""
        log = [e for e in self.change_log if e["action"] in ("pin", "move", "stroke", "answer")]
        if not log:
            return dict(last=None, recent=[], settled=False, small_ft=None,
                        message="Click on the real curve where the red trace is wrong.")
        small_ft = max(5.0, 0.005 * self._section_ft()); last = log[-1]
        small = lambda e: e["changed_ft"] <= small_ft
        settled = len(log) >= 2 and small(log[-1]) and small(log[-2])
        if settled:
            msg = "The last clicks changed very little - the trace has probably settled. Check it once more, then continue."
        elif small(last):
            msg = f"That click changed only {last['changed_ft']:.0f} ft of the trace."
        else:
            msg = f"That click moved {last['changed_ft']:.0f} ft of the trace (up to {last['max_px']:.0f} px)."
        return dict(last=last, recent=[e["changed_ft"] for e in log[-12:]], settled=settled, small_ft=round(small_ft, 1), message=msg)

    def pin(self, row: float, x: float, snap: bool = True, panel_x: bool = False, window_ft: float = 150.0):
        """Guided "Fix the trace" click: the trace must pass through (row, x) (hard constraint);
        only the stretch to the neighbouring pins is re-traced. Undoable (``undo``)."""
        return self._edit("pin", lambda: self.add_anchor(row, x, snap=snap, window_ft=window_ft, panel_x=panel_x))

    def circle_retrace(self, row: float, x: float, radius_px: float = 60.0, through: bool = False, panel_x: bool = False):
        """Cursor-circle fix: re-trace only the rows inside a circle (centre (row, x), sheet px), with the
        search limited to the circle's columns; the path enters and leaves at the current trace, so
        nothing outside the circle moves. ``through=True`` also pins the centre. Undoable."""
        def f():
            T = self.T; fy, fx = T["fy"], T["fx"]
            xp = float(x) if panel_x else float(self.sheet_to_panel(row, x))
            c = self._dp(row); rr = max(2, int(round(radius_px / fy)))
            a, b = max(0, c - rr), min(len(T["path_padded"]) - 1, c + rr)
            if b - a < 2:
                raise SessionError("circle too small")
            cx, rc = self._dpx(xp), radius_px / fx
            cost = T["cost"][a:b + 1].copy(); cols = np.arange(cost.shape[1], dtype=float)
            for k in range(cost.shape[0]):
                dy = (a + k - c) * fy
                half = np.sqrt(max(radius_px ** 2 - dy ** 2, 0.0)) / fx
                cost[k, np.abs(cols - cx) > max(half, 1.0)] += 50.0       # outside the circle: effectively forbidden
            P = T["path_padded"].copy()
            cons = [(0, float(P[a])), (b - a, float(P[b]))] if 0 < a or b < len(P) - 1 else []
            cons = [cc for cc in cons if not (cc[0] == 0 and a == 0) and not (cc[0] == b - a and b == len(P) - 1)]
            if through:
                cons.append((c - a, cx))
            p = T["params"]
            sub = ct.trace(cost, max_step=p["max_step"], smooth=p["smooth"], seg_weight=p["seg_weight"], anchors=cons,
                           anchor_tol=1, labels=T["labels"][a:b + 1], switch_cost=p["switch_cost"], use=p["use"],
                       paper_jump=p.get("paper_jump", 0.0), paper_free=p.get("paper_free", 0))
            P[a:b + 1] = sub; self._set_path(P); self._update_values()
            self.circles = getattr(self, "circles", []) + [(float(row), float(xp), float(radius_px), bool(through))]
            self.last_retrace = dict(dp_rows=(int(a), int(b)), sheet_rows=(float(T["rows"][a]), float(T["rows"][b])))
            return self.last_retrace
        return self._edit("circle", f)

    def node_snap(self, row: float, x: float, radius_px: float = 60.0, panel_x: bool = False, snap_px: float = 12.0):
        """Manual node edit (drag a node / force-click): the trace goes through (row, x) and, inside the
        circle of ``radius_px`` around it, follows the ink nearest to the straight lines entry -> node
        -> exit (entry/exit = the current trace at the circle's top and bottom). No DP and no model
        re-run: a local ink snap, so it is instant; nothing outside the circle moves. Undoable."""
        def f():
            T = self.T; fy, fx = T["fy"], T["fx"]; P = T["path_padded"].copy(); h = len(P)
            xp = float(x) if panel_x else float(self.sheet_to_panel(row, x))
            c = min(max(self._dp(row), 0), h - 1); rr = max(1, int(round(radius_px / fy)))
            a, b = max(0, c - rr), min(h - 1, c + rr)
            cx = self._dpx(xp)
            ks = np.arange(a, b + 1)
            ya = float(P[a]) if a < c else cx; yb = float(P[b]) if b > c else cx
            guide = np.where(ks <= c, np.interp(ks, [a, c], [ya, cx]), np.interp(ks, [c, b], [cx, yb]))
            cost = T["cost"]; W = cost.shape[1]; sw = max(1, int(round(snap_px / fx)))
            for i, k in enumerate(ks):
                if k == c or (k == a and a < c) or (k == b and b > c):
                    P[k] = guide[i]; continue
                dy = (k - c) * fy
                half = np.sqrt(max(radius_px ** 2 - dy ** 2, 0.0)) / fx
                lo = int(max(0, guide[i] - min(sw, half))); hi = int(min(W - 1, guide[i] + min(sw, half)))
                row_c = cost[k, lo:hi + 1]
                if row_c.size and row_c.min() < np.median(cost[k]):            # ink there: snap to it
                    cand = np.flatnonzero(row_c <= row_c.min() + 1e-6) + lo
                    P[k] = float(cand[np.argmin(np.abs(cand - guide[i]))])
                else:
                    P[k] = guide[i]
            P[c] = cx
            self._set_path(P); self._update_values()
            self.nodes = getattr(self, "nodes", []) + [(float(row), float(xp), float(radius_px))]
            self.last_retrace = dict(dp_rows=(int(a), int(b)), sheet_rows=(float(T["rows"][a]), float(T["rows"][b])))
            return self.last_retrace
        return self._edit("node", f)

    def unpin(self, index: int):
        if not 0 <= index < len(self.anchors):
            raise SessionError(f"no pin {index}")
        return self._edit("unpin", lambda: self.remove_anchor(index, self.anchor_window_ft.get(self.anchors[index], 150.0)))

    def move_pin(self, index: int, row: float, x: float, snap: bool = True, panel_x: bool = False):
        """Drag pin ``index`` to (row, x): both the old and the new stretch are re-traced."""
        if not 0 <= index < len(self.anchors):
            raise SessionError(f"no pin {index}")
        def f():
            a = self.anchors.pop(index); w = self.anchor_window_ft.pop(a, 150.0)
            self._rebuild_cost(); self._retrace_around(a[0], w)
            return self.add_anchor(row, x, snap=snap, window_ft=w, panel_x=panel_x)
        return self._edit("move", f)

    def add_stroke(self, points, panel_x: bool = False):
        """Drawn fix: [(row, x), ..] in drawing order. It replaces the curve over the rows it spans, one
        value per row (going back over rows keeps the last pass); pins inside those rows are dropped.
        Re-traces a little around it so the curve joins its ends."""
        if self.T is None:
            self.auto_trace()
        pts = [(float(r), float(x) if panel_x else float(self.sheet_to_panel(r, x))) for r, x in points]
        if len(pts) < 2 or len({self._dp(r) for r, _ in pts}) < 2:
            raise SessionError("drag the stroke along the curve (at least a few pixels up or down)")
        fy = float(self.T["fy"]); pts = one_value_per_row(pts, fy, self.T["row0"] + 0.5 * fy)   # DP row centres
        def f():
            k0, k1 = self._dp(pts[0][0]), self._dp(pts[-1][0])
            self.anchors = [a for a in self.anchors if not k0 <= self._dp(a[0]) <= k1]
            self.strokes.append(pts); self._rebuild_cost()
            ks = [self._dp(r) for r, _ in pts]; h = len(self.T["path_padded"]); m = 10
            self._retrace_rows(max(0, min(ks) - m), min(h - 1, max(ks) + m))
            return pts
        return self._edit("stroke", f)

    def remove_stroke(self, index: int):
        if not 0 <= index < len(self.strokes):
            raise SessionError(f"no stroke {index}")
        def f():
            st = self.strokes.pop(index); self._rebuild_cost()
            ks = [self._dp(r) for r, _ in st]; h = len(self.T["path_padded"])
            self._retrace_rows(max(0, min(ks) - 10), min(h - 1, max(ks) + 10))
        return self._edit("unstroke", f)

    # ---- spots to check: where an alternative path disagrees with the trace (not the confidence)
    def _alt_path(self):
        """Second-best path: same cost, pins and parameters, but the current path's corridor costs +0.6."""
        T = self.T; P = T["path_padded"]; C = T["cost"]; w = C.shape[1]; p = T["params"]
        band = max(1, int(round(6 / T["fx"])))
        C2 = C + np.where(np.abs(np.arange(w)[None, :] - P[:, None]) <= band, 0.6, 0.0)
        cons = [(self._dp(r), self._dpx(x)) for r, x in self.anchors]
        return ct.trace(C2, max_step=p["max_step"], smooth=p["smooth"], seg_weight=p["seg_weight"], anchors=cons or None,
                        anchor_tol=1, labels=T["labels"], switch_cost=p["switch_cost"], use=p["use"],
                       paper_jump=p.get("paper_jump", 0.0), paper_free=p.get("paper_free", 0))

    def _col_to_panel(self, col: float) -> float:
        T = self.T; ncol = T["cost"].shape[1]
        if T["pad"] and col < T["pad"]:
            return -0.05 * self.width
        if T["pad"] and col >= ncol - T["pad"]:
            return 1.05 * self.width
        return float((col - T["pad"]) * T["fx"] + T["fx"] / 2)

    def check_spots(self, max_gap: float = 0.25, max_spots: int = 30) -> list[dict]:
        """Places worth a look, with a plain-language question and the candidates:
        'crossover' = an almost equally good other line runs elsewhere here (crossing / touching curves);
        'wrap' = the trace leaves the track (off-scale); 'wrapped' = the trace followed the curve over the
        edge onto its wrapped part (read on the backup scale; "main" answers undo that); 'hidden' = a :attr:`hidden_intervals` stretch, written as
        null (always listed until answered). Answered spots are not asked again.
        Also sets ``disagreement`` (px per DP row, 0 = no doubt) used to highlight the trace."""
        if self._spots is not None:
            return self._spots
        T = self.T; P = T["path_padded"]; C = T["cost"]; fy = T["fy"]
        ppf = self.dm.px_per_ft if self.dm is not None else 10.0
        alt = self._alt_path(); dx = np.abs(alt - P).astype(float) * T["fx"]
        far = dx > max(8.0, 0.03 * self.width)
        from pylogdigitizer import scale_wraparound as sw
        dis = np.zeros(len(P)); spots = []
        done = [(d["k0"], d["k1"]) for d in self.decisions]
        seen = lambda a, b: any(a <= d1 and b >= d0 for d0, d1 in done)
        for a, b in sw.detect_wraps(far, max(3, int(round(3 * ppf / fy)))):
            ii = np.arange(a, b); gap = float(C[ii, alt[ii]].mean() - C[ii, P[ii]].mean())
            if gap > max_gap:
                continue
            dis[a:b] = dx[a:b]
            if seen(a, b):
                continue
            k = a + int(np.argmax(dx[a:b])); xs = sorted([("trace", float(P[k])), ("other", float(alt[k]))], key=lambda t: t[1])
            spots.append(dict(kind="crossover", k0=int(a), k1=int(b), k=int(k), score=(b - a) * fy / ppf * (1 - max(gap, 0) / max_gap),
                              question="Does the curve go left or right here?",
                              choices=[dict(id=side, label=f"{side.capitalize()} line" + (" (the current trace)" if src == "trace" else ""),
                                            x_panel=self._col_to_panel(c), current=src == "trace") for side, (src, c) in zip(("left", "right"), xs)]))
        self.disagreement = dis
        off = T["off_left"] | T["off_right"]
        for a, b in sw.detect_wraps(off, max(3, int(round(3 * ppf / fy)))):
            if seen(a, b):
                continue
            k = (a + b) // 2; right = bool(T["off_right"][k]); ncol = C.shape[1]; pad = T["pad"]
            lo, hi = pad, ncol - pad
            ink = np.flatnonzero(C[k, lo:hi] <= 0.05) + lo
            inside = None
            if len(ink):
                c = ink[-1] if right else ink[0]
                if abs(c - (hi - 1 if right else lo)) * T["fx"] < 0.5 * self.width:
                    inside = float(c)
            ch = [dict(id="off", label=f"Yes - it goes off the {'right' if right else 'left'} edge (wraps around)",
                       x_panel=1.05 * self.width if right else -0.05 * self.width, current=True)]
            if inside is not None:
                ch.append(dict(id="inside", label="No - it stays inside the track", x_panel=self._col_to_panel(inside), current=False))
            spots.append(dict(kind="wrap", k0=int(a), k1=int(b), k=int(k), score=(b - a) * fy / ppf,
                              question=f"The trace runs off the {'right' if right else 'left'} edge here. Does the real curve leave the track?",
                              choices=ch))
        if T.get("wrapped") is not None:          # stretches the tracer followed over the edge (wrap-around)
            right = (self.scale.get("wrap_side") or "right") == "right"
            for a, b in sw.detect_wraps(np.asarray(T["wrapped"], bool), 1):
                if seen(a, b):
                    continue
                k = (a + b) // 2
                spots.append(dict(kind="wrapped", k0=int(a), k1=int(b), k=int(k), score=1e5 + (b - a) * fy / ppf,   # always listed
                                  question=f"The curve goes off the {'right' if right else 'left'} edge here and comes back in at "
                                           "the other edge (it wraps around), so these depths are read on the backup scale. Right?",
                                  choices=[dict(id="wrapped", label="Yes - it wraps around (read on the backup scale)",
                                                x_panel=float(T["x"][k]), current=True),
                                           dict(id="main", label="No - read it on the main scale", x_panel=float(T["x"][k]), current=False)]))
        rows_dp = T["rows"]
        for r0, r1 in self.hidden_intervals:
            ii = np.flatnonzero((rows_dp >= r0) & (rows_dp <= r1))
            if not len(ii):
                continue
            a, b = int(ii[0]), int(ii[-1]) + 1
            if seen(a, b):
                continue
            k = (a + b) // 2
            spots.append(dict(kind="hidden", k0=a, k1=b, k=k, score=1e6 + (b - a) * fy / ppf,   # always listed
                              question="This curve's ink is hidden under another curve here. The line runs along that curve "
                                       "only to stay connected; these depths are written as null. Keep them null?",
                              choices=[dict(id="null", label="Yes - keep null here", x_panel=float(T["x"][k]), current=True),
                                       dict(id="trace", label="No - this ink is this curve: read the line here",
                                            x_panel=float(T["x"][k]), current=False)]))
        spots = sorted(sorted(spots, key=lambda s: -s["score"])[:max_spots], key=lambda s: s["k"])
        for i, s in enumerate(spots):
            r = float(T["rows"][s["k"]])
            s.update(id=i, row=r, row0=float(T["rows"][s["k0"]]), row1=float(T["rows"][min(s["k1"], len(P) - 1)]), score=round(s["score"], 1))
            for c in s["choices"]:
                c["x"] = float(self.panel_to_sheet(r, c["x_panel"]))
        self._spots = spots
        return spots

    def answer_spot(self, spot_id: int, choice: str):
        """Answer a check spot: pins the chosen candidate (or 'skip' = leave it as is) and records the
        decision (saved with the session and in the training data)."""
        sp = next((s for s in self.check_spots() if s["id"] == spot_id), None)
        if sp is None:
            raise SessionError(f"no spot {spot_id} (the list changed - reload it)")
        dec = dict(kind=sp["kind"], k0=sp["k0"], k1=sp["k1"], row=sp["row"], choice=choice)
        if sp["kind"] == "hidden" and choice in ("null", "trace"):
            def g():
                if choice == "trace":     # the user says this ink is the curve: read the line there
                    self.hidden_intervals = [iv for iv in self.hidden_intervals if iv[1] < sp["row0"] or iv[0] > sp["row1"]]
                    self._update_values()
                self.decisions.append(dec)
            return self._edit("answer", g)
        if sp["kind"] == "wrapped" and choice in ("wrapped", "main"):
            def w():
                if choice == "main":      # the user says it does not wrap here: main scale
                    self.main_intervals = sorted(self.main_intervals + [(sp["row0"], sp["row1"])])
                    self._update_values()
                self.decisions.append(dec)
            return self._edit("answer", w)
        if choice == "skip":
            return self._edit("answer", lambda: self.decisions.append(dec))
        c = next((c for c in sp["choices"] if c["id"] == choice), None)
        if c is None:
            raise SessionError(f"choice must be one of {[c['id'] for c in sp['choices']] + ['skip']}")
        off = c["x_panel"] < 0 or c["x_panel"] >= self.width
        def f():
            a = self.add_anchor(sp["row"], c["x_panel"], snap=not off, panel_x=True)
            dec["x_panel"] = a[1]; self.decisions.append(dec); return a
        return self._edit("answer", f)

    # ------------------------------------------------------------------ results
    def result(self) -> dict:
        if self.T is None:
            raise SessionError("no trace yet (auto_trace)")
        if self.dm is None:
            raise SessionError("no depth calibration (set_depth_anchors)")
        return dict(depth=self.dm(self.T["rows"]), value=np.asarray(self.values, float), conf=self.T["conf"],
                    rows=self.T["rows"], x_panel=self.T["x"], off_scale=self.T["off_left"] | self.T["off_right"])

    def _drawn_T(self) -> dict:
        """``T`` with the rows the value rules write as null (flat along a track edge, see
        ``workflows.clip_to_null``) marked null too, so the drawn line breaks where the LAS is empty."""
        T = self.T
        if self.dm is None or T.get("x") is None:
            return T
        from pylogdigitizer.workflows import color_curve_values
        v0 = np.asarray(self.values, float)
        vv = np.asarray(color_curve_values(self)[1], float)
        if len(vv) != len(v0):
            return T
        drop = ~np.isfinite(vv)          # every row the LAS leaves empty, also rows already null in the values
        if not drop.any():
            return T
        nul = np.zeros(len(v0), bool)
        if T.get("null") is not None:
            old = np.asarray(T["null"], bool)[:len(v0)]
            nul[:len(old)] = old
        return dict(T, null=nul | drop)

    def overlay(self, row_range=None, max_points: int = 6000) -> dict:
        """Trace polyline in sheet coords (decimated), anchors and depth anchors - for drawing."""
        out = dict(anchors=[], depth_anchors=[list(a) for a in self.depth_anchors], trace=[], section=self.section)
        if self.T is None:
            return out
        rows, xp = self.T["rows"], self.T["x"]
        i0, i1 = 0, len(rows)
        if row_range:
            i0, i1 = np.searchsorted(rows, row_range[0]), np.searchsorted(rows, row_range[1])
        st = max(1, (i1 - i0) // max_points)
        D = self._drawn_T(); nd = D.get("null")
        xpd = np.where(np.asarray(nd, bool)[:len(xp)], np.nan, xp) if nd is not None and len(nd) >= len(xp) else xp
        rr = rows[i0:i1:st]; xs = self.panel_to_sheet(rr, xpd[i0:i1:st])     # empty rows break the drawn line
        off = (self.T["off_left"] | self.T["off_right"])[i0:i1:st]; cf = self.T["conf"][i0:i1:st]
        out["trace"] = [[round(float(a), 1), round(float(b), 1), int(o), round(float(c), 2)] for a, b, o, c in zip(rr, xs, off, cf)]
        # the curve as drawn: the traced ink path, main and backup-scale pieces, broken at path
        # breaks and null rows (what the overlay draws; ``trace`` stays the per-row values)
        out["path"] = []
        for ln in ct.ink_path_lines(D):
            m = np.ones(len(ln["rows"]), bool)
            if row_range:
                m = (ln["rows"] >= row_range[0]) & (ln["rows"] < row_range[1])
            if m.sum() < 2:
                continue
            r = ln["rows"][m]; xs_ = self.panel_to_sheet(r, ln["x"][m])
            out["path"].append(dict(backup=ln["backup"], pts=[[round(float(a), 1), round(float(b), 1)] for a, b in zip(r, xs_)]))
        # curve anchors: runs of rows where the trace sits on the curve's own ink and guides the
        # ink path (at least ``min_run`` samples); drawn under the path, display only
        out["anchors_ink"] = []
        g = self.T.get("guide")
        if g is not None:
            g = np.asarray(g, bool)[:len(rows)].copy()
            g &= np.isfinite(np.asarray(xp, float)[:len(g)])
            min_run = 5
            d = np.diff(np.r_[0, g.astype(np.int8), 0])
            for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
                if b - a < min_run or b <= i0 or a >= i1:
                    continue
                a, b = max(a, i0), min(b, i1)
                sk = max(1, (b - a) // 200)
                r = rows[a:b:sk]; xs_ = self.panel_to_sheet(r, xp[a:b:sk])
                out["anchors_ink"].append([[round(float(u), 1), round(float(v), 1)] for u, v in zip(r, xs_)])
        cands = self.T.get("candidates") or []
        if len(cands) > 1:   # other curves in the track (n_curves > 1), drawn for the candidate picker
            out["candidates"] = []
            for k, t in enumerate(cands):
                cr = t["rows"][i0:i1:st]; cx = self.panel_to_sheet(cr, t["x"][i0:i1:st])
                sty = t.get("style") or {}
                out["candidates"].append(dict(index=k, picked=k == self.T.get("picked"), score=round(float(t.get("score", 0)), 3),
                                              width=round(float(sty.get("width", 0)), 1), ink=round(float(sty.get("ink", 0)), 2),
                                              dashed=bool(sty.get("dash_period", 0) > 0 or 0 < sty.get("ink", 1) < 0.7),
                                              trace=[[round(float(a), 1), round(float(b), 1)] for a, b in zip(cr, cx)]))
        out["anchors"] = [[r, float(self.panel_to_sheet(r, x)), x] for r, x in self.anchors]
        out["excluded"] = [[r, float(self.panel_to_sheet(r, x)), x] for r, x in self.excluded]
        out["backup_intervals"] = [list(a) for a in self.backup_intervals]
        out["hidden_intervals"] = [list(a) for a in self.hidden_intervals]
        out["main_intervals"] = [list(a) for a in self.main_intervals]
        out["present_intervals"] = [list(a) for a in self.present_intervals]
        out["present_intervals_user"] = bool(self.present_intervals_user)
        out["print_blocks"] = [list(a) for a in self.print_blocks]
        out["marks"] = [list(m) for m in self.marks]
        out["strokes"] = [[[r, float(self.panel_to_sheet(r, x))] for r, x in st] for st in self.strokes]
        return out

    def reference(self):
        """(depth, values) of the curve in the paired LAS, or None."""
        if not self.las_path or not Path(self.las_path).exists():
            return None
        from pylogdigitizer.las_export import read_las
        df = read_las(self.las_path).df()
        name = getattr(self, "ref_curve", None) or self.curve     # LAS mnemonic when it differs from the curve name
        if name not in df.columns:
            return None
        ref = df[name].dropna(); ref = ref[ref > -999]
        return ref.index.values.astype(float), ref.values.astype(float)

    def qc(self, plot_path: str | None = None) -> dict | None:
        """r / RMSE / bias / MAE vs the paired LAS (log10 for log scales), after +-20 ft alignment."""
        from pylogdigitizer import qc_compare as qc
        ref = self.reference()
        if ref is None or self.T is None or self.dm is None:
            return None
        R = self.result(); rv, tv = ref[1], R["value"]
        if self.scale["type"] == "log":
            rv = np.log10(np.clip(rv, 1e-3, None)); tv = np.log10(np.clip(tv, 1e-3, None))
        c = qc.compare(ref[0], rv, R["depth"], tv)
        if plot_path and len(c["grid"]):
            qc.qc_plot(c["grid"], c["ref"], c["test_aligned"], plot_path, f"{self.well} {Path(self.scan_path).name} {self.curve}"
                       f" ({len(self.anchors)} anchors)")
        m = dict(c["aligned"]); m.update(shift_ft=c["shift_ft"], n_anchors=len(self.anchors))
        return dict(metrics=m, compare=c)

    def resampled(self, step: float = 0.5):
        """(depth grid, values) on a regular ``step`` grid - what export_las writes."""
        from pylogdigitizer.las_export import resample
        R = self.result()
        return resample(R["depth"], R["value"], step)

    def export_las(self, path, step: float = 0.5, srvc: str = "pyLogDigitizer assisted") -> Path:
        from pylogdigitizer.las_export import write_las
        name = self.curve.split(":")[0]
        g, v = self.resampled(step)
        return write_las(path, g, {name: v}, units={name: UNITS.get(name, "")},
                         well={"WELL": self.well, "SRVC": srvc})

    # ------------------------------------------------------------------ persistence
    def calibration(self) -> dict:
        return dict(depth_anchors=[list(a) for a in self.depth_anchors], depth_source=self.depth_source,
                    px_per_ft=self.dm.px_per_ft if self.dm is not None else None, scale=dict(self.scale))

    def session_dict(self) -> dict:
        return dict(version=SESSION_VERSION, scan=self.scan_path, well=self.well, curve=self.curve, las=self.las_path,
                    auto_layout=self.auto_layout, x_range=self.x_range, rows_window=self.rows_window,
                    section=self.section, calibration=self.calibration(), anchors=[list(a) for a in self.anchors],
                    excluded=[list(a) for a in self.excluded], backup_intervals=[list(a) for a in self.backup_intervals],
                    hidden_intervals=[list(a) for a in self.hidden_intervals],
                    main_intervals=[list(a) for a in self.main_intervals],
                    present_intervals=[list(a) for a in self.present_intervals],
                    present_intervals_user=bool(self.present_intervals_user),
                    print_blocks=[list(a) for a in self.print_blocks],
                    marks=[list(m) for m in self.marks],
                    strokes=[[list(p) for p in st] for st in self.strokes], decisions=self.decisions,
                    trace_kw=self.trace_kw, edge_edits=[list(e) for e in getattr(self, "edge_edits", [])],
                    circles=[list(c) for c in getattr(self, "circles", [])],
                    nodes=[list(c) for c in getattr(self, "nodes", [])])

    def save_session(self, path) -> Path:
        """Save everything needed to replay this digitization (no image data)."""
        p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.session_dict(), indent=1, default=float), encoding="utf-8"); return p

    @classmethod
    def from_session_file(cls, path, root=None, layout=None, cost_mode: str | None = None,
                          ml_model_path: str | None = None, ml_weight: float | None = None) -> "AssistedSession":
        """Replay a saved session: same section, calibration, scale and anchors (global trace with
        all anchors). ``root`` resolves relative scan/LAS paths; ``layout`` reuses an analyzed Layout."""
        d = json.loads(Path(path).read_text(encoding="utf-8")); root = Path(root) if root else Path.cwd()
        fix = lambda p: (str(p) if (p is None or Path(p).is_absolute()) else str(root / p))
        sc_ = d["calibration"]["scale"]
        s = cls(fix(d["scan"]), curve=d["curve"], well=d["well"], las_path=fix(d.get("las")),
                track=(d["section"] or {}).get("track"), scale=(sc_["left"], sc_["right"]), scale_type=sc_["type"],
                backup=sc_["backup"], wrap_side=sc_["wrap_side"], use_hatch=sc_["use_hatch"],
                auto_layout=d.get("auto_layout", True), x_range=d.get("x_range"), rows=d.get("rows_window"),
                trace_kw=d.get("trace_kw"),
                cost_mode=cost_mode or d.get("cost_mode", "conventional"),
                ml_model_path=ml_model_path if ml_model_path is not None else d.get("ml_model_path"),
                ml_weight=ml_weight if ml_weight is not None else d.get("ml_weight"))
        if layout is not None:
            s.L, s.ink = layout, layout.ink
        else:
            if s.auto_layout:
                try:
                    s.L = wf.analyze_layout(s.scan_path, x_range=s.x_range, rows=s.rows_window); s.ink = s.L.ink
                except LayoutError:
                    s.L = None
            if s.ink is None:
                s.ink = load_ink(s.scan_path)
        s.set_depth_anchors(d["calibration"]["depth_anchors"]); s.depth_source = d["calibration"].get("depth_source", "saved")
        sec = d["section"]
        if sec["kind"] == "box":
            s.set_section(box=(sec["x0"], sec["x1"]), rows=sec["rows"])
        else:
            for n, dl, dr in d.get("edge_edits") or []:      # hand-moved track boundaries
                li, ri = s.L.edge_names.index(n + ".left"), s.L.edge_names.index(n + ".right")
                E = np.array(s.L.edges, float); E[:, li] += dl; E[:, ri] += dr; s.L.edges = E
            s.edge_edits = [tuple(e) for e in d.get("edge_edits") or []]
            s.set_section(track=sec["track"], rows=sec["rows"])
        s.backup_intervals = [tuple(x) for x in d.get("backup_intervals", [])]
        s.hidden_intervals = [tuple(x) for x in d.get("hidden_intervals", [])]
        s.main_intervals = [tuple(x) for x in d.get("main_intervals", [])]
        s.present_intervals = [tuple(x) for x in d.get("present_intervals", [])]
        s.present_intervals_user = bool(d.get("present_intervals_user", False))
        s.print_blocks = [tuple(x) for x in d.get("print_blocks", [])]
        s.marks = [list(m) for m in d.get("marks", [])]
        s.auto_trace(anchors_panel=d.get("anchors") or None, excluded=d.get("excluded") or None, strokes=d.get("strokes") or None)
        for r, x, rad, thr in d.get("circles") or []:            # cursor-circle re-traces, in order
            s.circle_retrace(r, x, radius_px=rad, through=thr, panel_x=True)
        for r, x, rad in d.get("nodes") or []:                   # manual node snaps, in order (after circles)
            s.node_snap(r, x, radius_px=rad, panel_x=True)
        s.decisions = [dict(x) for x in d.get("decisions", [])]
        return s

    def save_training(self, root) -> Path:
        """Save image crop + curve mask + trace + calibration + metadata (ml_training_data format)."""
        from pylogdigitizer import ml_training_data as mtd
        R = self.result(); r0 = self.section["rows"][0]
        trace = dict(sheet_row=R["rows"], panel_row=R["rows"] - r0, x_panel=R["x_panel"], depth_ft=R["depth"],
                     value=R["value"], conf=R["conf"], off_scale=R["off_scale"])
        meta = dict(well=self.well, scan=Path(self.scan_path).name, scan_path=self.scan_path, curve=self.curve,
                    track=self.section.get("track", "box"), section=self.section, panel_rows=self.section["rows"],
                    width=self.width, source="assisted_tracing", backend=ct.backend(), n_anchors=len(self.anchors),
                    excluded=[list(a) for a in self.excluded], picks=[list(a) for a in self.anchors],
                    strokes=[[list(p) for p in st] for st in self.strokes], decisions=self.decisions,
                    n_strokes=len(self.strokes))
        qcr = self.qc()
        if qcr:
            meta["qc"] = {k: v for k, v in qcr["metrics"].items() if k != "reason"}
        return mtd.save_correction(root, self.pan, trace, self.anchors, self.calibration(), meta)
