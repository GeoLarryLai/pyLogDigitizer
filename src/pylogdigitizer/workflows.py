# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""workflows: end-to-end conventional digitization of one curve.

Orchestration only - the logic lives in the modules:
scan_io.load_ink -> scan_cleanup.deskew_blocks -> track_grid_detection.find_probe / follow_lines /
rectify -> depth_calibration.choose_labels / ocr_depth_labels / calibrate_labels /
validate_depth_map -> curve_tracing.trace_track -> scale_calibration -> scale_wraparound.

Every stage fails loudly (LayoutError / CalibrationError with a hint) instead of returning
garbage. Overrides (x_range, rows, width, first_depth, label_interval) are optional.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import time
import numpy as np

from pylogdigitizer.scan_io import load_ink, read_info
from pylogdigitizer import scan_cleanup as scl, track_grid_detection as tgd, depth_calibration as dc
from pylogdigitizer import scale_calibration as sc, curve_tracing as ct, scale_wraparound as sw
from pylogdigitizer import header_ocr as hdo
from pylogdigitizer.track_grid_detection import LayoutError
from pylogdigitizer.depth_calibration import CalibrationError

__all__ = ["Layout", "analyze_layout", "calibrate_depth", "digitize_curve", "trace_to_values", "section_rows", "LayoutError", "CalibrationError", "SectionChoiceNeeded", "prepare_color_scan", "open_color_curve", "color_curve_values", "apply_auto_backup", "trace_wraps", "trace_separately", "trace_by_lines"]


@dataclass
class Layout:
    ink: np.ndarray                 # deskewed ink of the working strip
    x_offset: int
    y_offset: int
    skew_deg: np.ndarray            # per-block skew angles
    tracks: list[dict]              # panels detected in the probe block
    probe_row: int
    centers: np.ndarray             # block centre rows for boundary following
    edges: np.ndarray               # followed boundary x per block [n_blocks, n_lines]
    edge_names: list[str]
    labels: list[dict] = field(default_factory=list)
    label_mode: str = "none"
    label_scores: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    _depth_panel: np.ndarray | None = field(default=None, repr=False)
    _ocr_values: list | None = field(default=None, repr=False)
    sections: list = field(default_factory=list, repr=False)   # [(labels, mode, scores)] per depth-label lattice
    layout_mode: str = "default"    # "default", "thin_borders" or "grey_thin_borders" (grey-grid retry)
    scan_dpi: float = 300.0         # scan resolution (scans outside 200-400 dpi are resampled to 300 dpi, see scan_io)
    resolution_note: str = ""       # set when the resolution was unknown and 300 dpi was assumed

    def with_section(self, i: int) -> "Layout":
        """The same layout using the i-th depth-label lattice (a sheet can hold e.g. a 2" and a 5" log)."""
        import dataclasses
        lab, mode, sc_ = self.sections[i]
        out = dataclasses.replace(self, labels=lab, label_mode=mode, label_scores=sc_, _ocr_values=None)
        out._ocr_engine = None
        return out

    def width_of(self, name: str) -> int:
        li, ri = self.edge_names.index(name + ".left"), self.edge_names.index(name + ".right")
        return int(round(np.median(self.edges[:, ri] - self.edges[:, li])))

    def panel(self, name: str, rows: tuple[int, int], width: int | None = None) -> np.ndarray:
        """Rectified panel between two followed boundaries, e.g. name='track1' or 'depth'."""
        li, ri = self.edge_names.index(name + ".left"), self.edge_names.index(name + ".right")
        return tgd.rectify(self.ink, rows, self.centers, self.edges[:, li], self.edges[:, ri],
                           width or self.width_of(name))

    @property
    def track_names(self) -> list[str]:
        return [n[:-5] for n in self.edge_names if n.endswith(".left") and n.startswith("track")]

    @property
    def label_rows(self) -> np.ndarray:
        return np.array([l["row"] for l in self.labels], float)


GREY_INK_THRESHOLD = 200   # grey-grid retry: luminance below this counts as ink


def analyze_layout(path, x_range: tuple[int, int] | None = None, rows: tuple[int, int] | None = None,
                   block: int = 800, deskew_block: int = 2000) -> Layout:
    """Load the sheet (or the optional ``x_range``/``rows`` window), deskew, find the first stable
    track layout below the header, follow the boundaries and pick the depth labels.

    If no layout is found, the sheet is retried with mid-grey counted as ink and thin track
    borders accepted (grey-grid digital plots). When the default pass only succeeded through a
    fallback detector, a thin-border layout (continuous borders) is preferred when it only adds
    track splits to it (same depth column, every edge kept).
    ``L.layout_mode`` records which pass worked."""
    t0 = time.time()
    info = read_info(path)
    x0, x1 = x_range or (0, info["width"])
    r0, r1 = rows or (0, info["height"])
    ink = load_ink(path, (x0, r0, x1, r1))
    ink, ang = scl.deskew_blocks(ink, deskew_block)
    mode = "default"
    try:
        probe, tracks = tgd.find_probe(ink, block)
    except LayoutError:
        # Digital plots (e.g. Eli / Gemini triple combos) draw the grid and the thin track
        # borders in mid-grey (128,128,128), which the default ink threshold drops. Retry
        # with grey counted as ink and thin (>= 3 px) borders accepted.
        ink_g = load_ink(path, (x0, r0, x1, r1), threshold=GREY_INK_THRESHOLD)
        ink_g, ang_g = scl.deskew_blocks(ink_g, deskew_block)
        probe, tracks = tgd.find_probe(ink_g, block, thin_borders=True)
        ink, ang, mode = ink_g, ang_g, "grey_thin_borders"
    else:
        # A fallback detector (grid spacing / horizontal grid) can merge neighbouring tracks
        # whose shared border is thin (e.g. the 1-bit working images of a colour digital
        # plot). Prefer a thin-border layout when it is valid, keeps the same depth column
        # and resolves more tracks.
        if tracks and tracks[0].get("detector") != "detect_tracks":
            try:
                probe_t, tracks_t = tgd.find_probe(ink, block, thin_borders=True)
            except LayoutError:
                tracks_t = []
            # accepted only when it ADDS splits to the layout that already worked (every edge of
            # the fallback layout is kept), so a scan read correctly before is never re-split
            if (tracks_t and tracks_t[0].get("detector") == "detect_tracks_thin"
                    and len(tracks_t) > len(tracks) and tgd.same_depth_column(tracks, tracks_t)
                    and tgd.only_adds_splits(tracks, tracks_t)):
                probe, tracks, mode = probe_t, tracks_t, "thin_borders"
    names, xs = [], []
    k = 0
    for t in tracks:
        nm = "depth" if t["kind"] == "depth" else f"track{(k := k + 1)}"
        names += [nm + ".left", nm + ".right"]; xs += [t["grid_x"][0], t["grid_x"][-1]]
    t2 = time.time()
    cen_dn, e_dn = tgd.follow_lines(ink, xs, block=block, rows=(probe, ink.shape[0]))
    cen_up, e_up = tgd.follow_lines(ink[::-1], xs, block=block, rows=(ink.shape[0] - probe, ink.shape[0]))
    cen_up = ink.shape[0] - np.asarray(cen_up, float)
    e_up = np.asarray(e_up, float).reshape(-1, len(xs)); e_dn = np.asarray(e_dn, float).reshape(-1, len(xs))
    centers = np.r_[cen_up[::-1], cen_dn]; edges = np.r_[e_up[::-1], e_dn]
    if len(centers) == 0:
        raise LayoutError("track boundaries could not be followed (sheet too short?)")
    if mode != "default" and len(edges):
        # digital plots are perfectly straight: 1 px jitter between followed blocks would only
        # make rectify() stretch the panels row by row, which garbles the depth labels
        med = np.median(edges, axis=0)
        flat = np.ptp(edges, axis=0) <= 2
        edges[:, flat] = med[flat]
    L = Layout(ink, x0, r0, ang, tracks, probe, centers, edges, names)
    L.layout_mode = mode
    L.scan_dpi, L.resolution_note = float(info.get("scan_dpi") or 300.0), info.get("resolution_note") or ""
    t3 = time.time()
    dcol = L.panel("depth", (0, ink.shape[0]))
    if mode != "default":
        # thin-border digital plots: drop the border lines themselves from the depth column,
        # so the full-height rules do not hide the label rows
        dt = next(t for t in tracks if t["kind"] == "depth")
        tl = max(0, int(dt["left"] - dt["grid_x"][0]) + 1)
        tr_ = max(0, int(dt["grid_x"][-1] - dt["right"]) + 1)
        li, ri = L.edge_names.index("depth.left"), L.edge_names.index("depth.right")
        lft, rgt = edges[:, li] + tl, edges[:, ri] - tr_
        # one output column per source column (the -0.5 keeps rectify's pixel-centre sampling
        # on integer columns instead of rounding .5 values alternately up and down)
        dcol = tgd.rectify(ink, (0, ink.shape[0]), centers, lft - 0.5, rgt - 0.5,
                           int(round(float(np.median(rgt - lft)))))
    L._depth_panel = dcol
    L.labels, L.label_mode, L.label_scores = dc.choose_labels(dcol, row_min=probe)
    L.sections = [(L.labels, L.label_mode, L.label_scores)]
    while len(L.sections[-1][0]) >= 3 and len(L.sections) < 4:      # further log sections lower on the sheet
        lr = [l["row"] for l in L.sections[-1][0]]
        start = lr[-1] + 1.5 * float(np.median(np.diff(lr)))
        if start >= ink.shape[0] - 1000:
            break
        lab, mode, sc_ = dc.choose_labels(dcol, row_min=start)
        if len(lab) < 5:
            break
        L.sections.append((lab, mode, sc_))
    for i, (lab, mode, sc_) in enumerate(L.sections):   # labels the lattice pick missed (upper / repeat sections)
        if len(lab) < 3:
            continue
        sp = float(np.median(np.diff([l["row"] for l in lab])))
        lo = probe if i == 0 else L.sections[i - 1][0][-1]["row"] + 0.5 * sp
        hi = L.sections[i + 1][0][0]["row"] - 0.5 * sp if i + 1 < len(L.sections) else ink.shape[0]
        L.sections[i] = (dc.extend_labels(dcol, lab, lo, hi), mode, sc_)
    L.labels = L.sections[0][0]
    L.timings = dict(load_deskew_s=t2 - t0, follow_s=t3 - t2, labels_s=time.time() - t3)
    return L


def calibrate_depth(L: Layout, track: str = "track1", first_depth: float | None = None,
                    label_interval: float | None = None, use_ocr: bool = True, validate: bool = True):
    """Depth map for the label lattice of ``L``. OCR (``use_ocr``: True = auto engine - RapidOCR, else
    RapidOCR -, False, or 'rapidocr'; see ocr_engines)
    reads the labels; ``first_depth`` is the fallback / cross-check. Returns (DepthMap, anchors,
    residuals, checks). Raises CalibrationError with a hint."""
    rows = L.label_rows
    if len(rows) < 3:
        raise CalibrationError(f"{len(rows)} depth labels found (scores {L.label_scores}); need >= 3 on a regular "
                               "lattice - check the depth column in the detection figure or pass rows=")
    values = None
    engine = use_ocr if isinstance(use_ocr, str) else "auto"     # use_ocr: True/False or an engine name
    if use_ocr and dc.ocr_available(engine):
        from pylogdigitizer import ocr_engines
        engine = ocr_engines.resolve(engine)
        if L._ocr_values is None or getattr(L, "_ocr_engine", engine) != engine:
            dcol = L._depth_panel if L._depth_panel is not None else L.panel("depth", (0, L.ink.shape[0]))
            L._ocr_values = [v for _, v in dc.ocr_depth_labels(dcol, L.labels, engine=engine)]
            L._ocr_engine = engine
        values = L._ocr_values
    a0, a1 = int(max(0, rows[0] - 300)), int(min(L.ink.shape[0], rows[-1] + 300))
    panel = L.panel(track, (a0, a1))
    c, major = tgd.grid_rows(panel, 0.6)
    heavy = c[major] + a0
    dm, anchors, res, info = dc.calibrate_labels(rows, heavy, values, first_depth, label_interval, line_rows=c + a0)
    # pixel sizes count as 300 dpi: scan_io resamples scans outside 200-400 dpi to 300 dpi on load
    checks = dc.validate_depth_map(dm, anchors, res, L.ink.shape[0] - L.probe_row, dpi=300.0, n_labels=len(rows)) if validate else {}
    checks.update(info)
    checks["scan_dpi"] = getattr(L, "scan_dpi", 300.0)
    if getattr(L, "resolution_note", ""):
        checks["resolution_note"] = L.resolution_note
    return dm, anchors, res, checks


LINE_HINTS = ("thin", "thick", "dashed", "dotted", "solid", "left", "right")


def check_line_hint(h: str) -> str:
    """Validate a per-well line hint (appearance or position of this curve's line in its track)."""
    if h not in LINE_HINTS:
        raise ValueError(f"line_hint must be one of {LINE_HINTS}, got {h!r}")
    return h


def digitize_curve(path, track: str, scale: tuple[float, float], first_depth: float | None = None,
                   depth_range: tuple[float, float] | None = None, width: int | None = None,
                   backup: tuple[float, float] | None = None, wrap_side: str = "right",
                   use_hatch: bool = True, label_interval: float | None = None, layout: Layout | None = None,
                   x_range=None, rows=None, scale_type: str = "linear", use_ocr: bool = True,
                   section: int | None = None, grid_rectify: bool = False, skip_empty: bool = True, **trace_kw) -> dict:
    """Conventional end-to-end digitization of one curve.

    ``scale`` = (value at left edge, value at right edge) of ``track`` (reversed allowed, e.g. DT
    (100, 40)); ``scale_type`` 'linear' or 'log' (e.g. ILD (0.2, 2000)). ``backup`` = backup-scale
    (left, right) values; ``wrap_side`` is the edge the curve leaves through ('right' = GR 0-150
    re-entering from the left on 150-300; 'left' = DT 100->40 re-entering from the right on
    160->100). ``depth_range`` defaults to the label lattice extent (+-1 label spacing), which
    excludes repeat sections. ``section``: which log section to use when the sheet holds more than
    one (e.g. a 2" and a 5" print); without it the one overlapping ``depth_range`` or clearly matching
    the header depths is used, otherwise :class:`SectionChoiceNeeded` lists the sections. Returns dict(depth, value, conf, layout, depth_map, anchors,
    residuals, checks, trace, wraps, panel_rows, panel).
    ``skip_empty``: find stretches where a curve is drawn and trace each one independently, leaving gaps and printed headers or legends as NaN (on by default).
    A reference LAS is never used to find those intervals."""
    L = layout or analyze_layout(path, x_range=x_range, rows=rows)
    if track not in L.track_names:
        raise LayoutError(f"{track} not found; detected tracks: {L.track_names}")
    L, (dm, anc, res, checks) = _pick_section(L, track, first_depth, label_interval, use_ocr, depth_range, section)
    lo_row, hi_row = section_rows(L, anc, checks)
    if depth_range is None:
        depth_range = (float(dm(lo_row)), float(dm(hi_row)))
    r0 = int(max(lo_row, dm.inverse(depth_range[0]))); r1 = int(min(hi_row, dm.inverse(depth_range[1])))
    if r1 - r0 < 50:
        raise CalibrationError(f"depth_range {depth_range} is outside the calibrated section "
                               f"({dm(lo_row):.0f}-{dm(hi_row):.0f} ft)")
    width = width or L.width_of(track)
    pan = L.panel(track, (r0, r1), width)
    if grid_rectify:   # straighten bent grid lines inside the track before tracing (0.1.3)
        from pylogdigitizer import grid_rectify as gr
        pan, lat = gr.rectify_panel(pan)
        checks["grid_lines"] = 0 if lat is None else int(lat.X.shape[1])
    nc = int(trace_kw.pop("n_curves", 1)); pick = trace_kw.pop("pick", "auto")
    vec = None
    vmode = trace_kw.pop("vector_trace", False)
    # "model": re-trace on the ONNX segmenter's curve ink (bundled default model unless seg_model=...)
    amode = trace_kw.pop("appearance_trace", False)
    if amode not in (False, None, "model"):
        raise ValueError("appearance_trace must be 'model' (or off)")
    seg_model = trace_kw.pop("seg_model", None)
    seed_curves = trace_kw.pop("seed_curves", False)   # independent seeds for multi-curve tracks
    # per-well/track line hint for scans without a readable legend: which seeded line is this curve
    # ("thin"/"thick"/"dashed"/"solid"/"left"/"right"). Appearance only, never LAS values.
    line_hint = trace_kw.pop("line_hint", None)
    if line_hint:
        check_line_hint(line_hint); seed_curves = True
    spikes = trace_kw.pop("spikes", None)              # model mode with a backup scale: read fast off-scale spikes
    clip_null = trace_kw.pop("clip_null", None)        # null where the curve is clipped at the track edge (default: on with "model")
    if vmode:   # vectorize first, drop grid vectors, trace curve vectors only
        from pylogdigitizer import vectorize as vz
        if vmode == "v1":
            vec = vz.vector_separate(pan, n_curves=nc)
        else:     # linked chains; text is decided on vectors, so the raster text mask is off
            vec = vz.vector_separate_v2(pan, n_curves=nc)
            if vmode != "v2_mask":
                trace_kw["mask_other"] = False
            checks["vector_rescued"] = vec["n_rescued"]; checks["vector_text_fixed"] = vec["n_text_fixed"]
        checks["vector_segments"] = int(sum(s is not None for s in vec["V"]["segs"]))
        checks["vector_grid_segments"] = int((vec["cls"] == vz.GRID).sum())
    tpan = pan if vec is None else vec["curve_ink"]
    if nc <= 1:
        trace_kw.pop("pick_margin", None)   # multi-curve only
    if backup is not None and nc <= 1:      # a backup scale: the curve can wrap; follow it over the edge
        trace_kw.setdefault("wrap", wrap_side)
    def _trace(pan, row0, **kw):
        if nc > 1:
            return ct.trace_multi(pan, row0, n_curves=nc, pick=pick, **kw)
        return ct.trace_track(pan, row0, **kw)
    if skip_empty:
        from pylogdigitizer.curve_presence import trace_skipping_gaps
        T = trace_skipping_gaps(_trace, tpan, r0, px_per_ft=dm.px_per_ft, **trace_kw)
        checks["present_intervals"] = T.get("present_intervals") or []
        checks["presence"] = T.get("presence")
    else:
        T = _trace(tpan, r0, px_per_ft=dm.px_per_ft, **trace_kw)
    if nc > 1 and T.get("candidates") is not None:
        checks["curves_traced"] = len(T["candidates"]); checks["curve_picked"] = T["picked"]
        checks["curve_scores"] = [round(float(t["score"]), 3) for t in T["candidates"]]
    if vec is not None and vmode not in ("v1", "v2_nochain"):
        T = vz.apply_chains(T, vec, pan.shape, n_curves=nc)
        checks["vector_fallback_rows"] = int(T.get("vector_fallback", 0))
    if amode == "model":   # ONNX segmenter: curve ink only; candidates re-traced on it
        import time as _t
        from pylogdigitizer import appearance_trace as at
        from pylogdigitizer.scan_segmenter import curve_probability, default_model
        t0 = _t.time()
        cp = curve_probability(pan, seg_model or default_model())
        cink = np.asarray(pan, bool) & (cp > 0.5)
        cands = T.get("candidates") or [T]
        seeded = at.seeded_multi_trace(cink, int(T["fy"]), len(cands)) if (len(cands) > 1 and seed_curves) else []
        if len(seeded) == len(cands):     # independent seeds; roles from the pick rule or the line hint
            order = at.match_to(cands, seeded)
            if line_hint:
                k = at.role_by_style(seeded, line_hint); pi = cands.index(T) if T in cands else 0
                rest = [sd for j, sd in enumerate(seeded) if j != k]
                order = rest[:pi] + [seeded[k]] + rest[pi:]
                checks["seed_styles"] = [dict(width=round(float(np.median(sd["width"])), 1), gap=round(sd["gap_frac"], 3)) for sd in seeded]
            for t, sd in zip(cands, order):
                nx = sd["x"][:len(t["x"])]
                t["off_left"] = nx <= 1; t["off_right"] = nx >= width - 2
                at._set_x(t, nx, np.ones(len(nx), bool))
            checks["seeded"] = [round(float(sd["seed_x"]), 1) for sd in seeded]
            checks["reseeds"] = [sd["reseeds"] for sd in seeded]
        else:
            T = at.apply_identity(T, cink)
        checks["seg_curve_frac"] = round(float((cp > 0.5).mean()), 4)
        checks["appearance_s"] = round(_t.time() - t0, 1)
    trace_kw.setdefault("reseed_edge_wraps", True)
    if trace_kw.get("reseed_edge_wraps", True) and T.get("wrapped") is not None:
        w = trace_kw.get("wrap") if trace_kw.get("wrap") in ("right", "left") else wrap_side
        if w in ("right", "left"):
            T = ct.reseed_opposite_edge_wraps(T, tpan if tpan is not None else pan, w, px_per_ft=dm.px_per_ft)
    v, wr = trace_to_values(pan, T, width, scale, scale_type, backup, wrap_side, use_hatch, also_detect=True)
    if skip_empty and T.get("null") is not None:
        n = min(len(v), len(T["null"]))
        v = np.asarray(v, float).copy()
        v[:n] = np.where(np.asarray(T["null"])[:n], np.nan, v[:n])
    iw = []
    if amode == "model" and backup is not None:   # explicit wrap transition onto the backup curve
        mk = sc.log_scale if scale_type == "log" else sc.linear_scale
        wb = at.wrap_backup(cink, np.asarray(T["x"], float), int(T["fy"]), width, wrap_side)
        for a, b, xb in wb:
            v[a:b] = mk(0, width, *backup)(xb)
        checks["model_wraps"] = [(int(a), int(b)) for a, b, _ in wb]
        # overflow wraps the tracer bridged with a connector: re-read on the inked samples only
        fx = np.asarray(T["x"], float); nfx = len(fx)
        Bk = at.band_ink(cink, int(T["fy"]), nfx, dilate=1)
        xi = np.clip(np.nan_to_num(fx).astype(int), 0, Bk.shape[1] - 1)
        Cs = np.c_[np.zeros(len(Bk), np.int32), np.cumsum(Bk, axis=1, dtype=np.int32)]
        kk = np.arange(min(nfx, len(Bk)))
        on = np.zeros(nfx, bool)
        on[kk] = (Cs[kk, np.minimum(xi[kk] + 4, Bk.shape[1])] - Cs[kk, np.maximum(xi[kk] - 3, 0)]) > 0
        iw, cm = sw.ink_jump_wraps(fx, on, width, wrap_side)
        inwb = np.zeros(nfx, bool)
        for a, b, _ in wb:
            inwb[a:b] = True
        bsv = mk(0, width, *backup)(fx)
        for a, b in iw:
            seg = np.arange(a, b); seg = seg[~inwb[seg]]
            v[seg] = bsv[seg]
        v[cm[:len(v)]] = np.nan
        checks["ink_wraps"] = [(int(a), int(b)) for a, b in iw]; checks["connector_null"] = int(cm.sum())
        if spikes if spikes is not None else True:     # fast spikes off the scale: backup peak, else null
            sp = at.spike_excursions(cink, np.asarray(T["x"], float), int(T["fy"]), width, wrap_side)
            to_v = mk(0, width, *backup)
            for i, f in sp.items():
                if i < len(v):
                    v[i] = to_v(np.array([f * (width - 1)]))[0] if np.isfinite(f) else np.nan
            checks["spikes"] = dict(backup=int(sum(np.isfinite(f) for f in sp.values())), clipped=int(sum(not np.isfinite(f) for f in sp.values())))
    if (clip_null if clip_null is not None else amode == "model"):
        v = clip_to_null(np.asarray(v, float), np.asarray(T["x"], float), width, wr,
                         [(a, b) for a, b, _ in (wb if amode == "model" and backup is not None else [])] + list(iw))
        checks["clipped_null"] = int(np.isnan(v).sum())
    checks.update(width=width, rows=(r0, r1), depth_top=round(float(dm(r0)), 1), depth_base=round(float(dm(r1)), 1),
                  label_mode=L.label_mode, n_wraps=len(wr), probe_row=L.probe_row)
    if use_ocr:
        try:
            hd = header_depth_info(L)
            checks["header_depths"] = {k: hd[k] for k in ("top", "bottom")}
            wmsg = hdo.depth_range_warning(checks["depth_top"], checks["depth_base"], hd)
            if wmsg:
                checks["depth_mismatch"] = wmsg
        except Exception as e:                       # header check is advisory only
            checks["header_depths_error"] = str(e)
    return dict(depth=dm(T["rows"]), value=v, conf=T["conf"], layout=L, depth_map=dm, anchors=anc,
                residuals=res, checks=checks, trace=T, wraps=wr, panel_rows=(r0, r1), panel=pan, vector=vec,
                grid_lattice=lat if grid_rectify else None)


class SectionChoiceNeeded(CalibrationError):
    """The sheet holds more than one log section (e.g. a 2" and a 5" print) and nothing says which
    one is wanted. ``sections``: list of dict(index, top, base, row0, row1, px_per_ft)."""
    def __init__(self, sections: list[dict]):
        self.sections = sections
        lst = "; ".join(f"section={c['index']}: {c['top']:.0f}-{c['base']:.0f} ft" for c in sections)
        super().__init__(f"This sheet has {len(sections)} log sections ({lst}). Choose one: pass section=<number> "
                         "or depth_range=(top, base). In the app, click the section on the scan.")


def las_depth_range(las_path, curve: str | None = None) -> tuple[float, float] | None:
    """Finite depth span of a reference LAS (one curve, or the whole file)."""
    from pylogdigitizer.las_export import read_las
    df = read_las(las_path).df()
    if curve and curve in df.columns:
        s = df[curve].dropna()
        s = s[s > -999]
        d = s.index.values.astype(float) if len(s) else np.array([])
    else:
        d = df.index.values.astype(float)
    d = d[np.isfinite(d)]
    if not len(d):
        return None
    return float(np.min(d)), float(np.max(d))


def _section_list(cands) -> list[dict]:
    out = []
    for i, Li, cal in cands:
        lo, hi = section_rows(Li, cal[1], cal[3])
        anc = cal[1] or []
        ads = [float(d) for _, d in anc] or [float(cal[0](lo)), float(cal[0](hi))]
        out.append(dict(index=i, top=round(float(cal[0](lo)), 1), base=round(float(cal[0](hi)), 1),
                        row0=float(lo), row1=float(hi), px_per_ft=round(float(cal[0].px_per_ft), 2),
                        anchor_top=round(min(ads), 1), anchor_base=round(max(ads), 1)))
    return out


def section_interval_score(sec: dict, lo: float, hi: float) -> float:
    """How well a log section covers a known depth interval (a user-typed span).

    Overlap with the section's *label/anchor* depths is used first, so a wrong linear
    model that extrapolates across the whole sheet cannot swallow a short interval.
    If there is no overlap, the (negative) gap to the nearest anchor end still ranks
    the closest section so a known interval can pick one without guessing.
    """
    a0 = float(sec.get("anchor_top", sec["top"]))
    a1 = float(sec.get("anchor_base", sec["base"]))
    if a1 < a0:
        a0, a1 = a1, a0
    ov = min(a1, hi) - max(a0, lo)
    if ov > 0:
        return ov
    if a1 < lo:
        return a1 - lo
    if a0 > hi:
        return hi - a0
    return ov


def _header_match(sections: list[dict], hd: dict) -> list[int]:
    """Sections whose top and base both agree with the header's logged interval (within 5 % of the
    section length, at least 50 ft)."""
    top, bot = hd.get("top"), hd.get("bottom")
    if top is None or bot is None:
        return []
    out = []
    for c in sections:
        tol = max(50.0, 0.05 * (c["base"] - c["top"]))
        if abs(c["top"] - top) <= tol and abs(c["base"] - bot) <= tol:
            out.append(c["index"])
    return out


def _pick_section(L: Layout, track, first_depth, label_interval, use_ocr, depth_range=None, section=None):
    """(layout, calibrate_depth result) for one log section. One section on the sheet: use it.
    Several: use ``section`` if given, else the section whose label/anchor depths best cover
    a caller-supplied ``depth_range`` (a user-typed span only — never a reference LAS
    interval), else the one the header's top/bottom depths clearly match; otherwise raise
    :class:`SectionChoiceNeeded` - no guessing. A paired LAS is not used here."""
    if section == "auto":
        section = None
    if section is not None:
        i = int(section)
        L2 = L if L.labels is L.sections[i][0] else L.with_section(i)
        cal = calibrate_depth(L2, track, first_depth, label_interval, use_ocr)
        cal[3]["section_used"] = int(section)
        return L2, cal
    if len(L.sections) <= 1:
        return L, calibrate_depth(L, track, first_depth, label_interval, use_ocr)
    cands, errors = [], []
    for i in range(len(L.sections)):
        Li = L if i == 0 else L.with_section(i)
        try:
            cands.append((i, Li, calibrate_depth(Li, track, first_depth if i == 0 else None, label_interval, use_ocr)))
        except CalibrationError as e:
            errors.append(e)
    if not cands:
        raise errors[0]
    if len(cands) == 1:
        return cands[0][1], cands[0][2]
    secs = _section_list(cands)
    pick, why = [], ""
    if depth_range is not None:
        lo, hi = float(depth_range[0]), float(depth_range[1])
        i = max(secs, key=lambda c: section_interval_score(c, lo, hi))["index"]
        i, Li, cal = next(c for c in cands if c[0] == i)
        cal[3].update(sections=secs, section_used=i, section_reason="depth_range")
        return Li, cal
    if use_ocr:
        try:
            pick = _header_match(secs, header_depth_info(L)); why = "header depths"
        except Exception:
            pick = []
    if len(pick) != 1:
        raise SectionChoiceNeeded(secs)
    i, Li, cal = next(c for c in cands if c[0] == pick[0])
    cal[3].update(sections=secs, section_used=i, section_reason=why)
    return Li, cal


def header_depth_info(L: Layout) -> dict:
    """Logged depth interval read from the sheet header (cached on the layout)."""
    hd = getattr(L, "_header_depths", None)
    if hd is None:
        hd = hdo.header_depths(L.ink, L.probe_row)
        L._header_depths = hd
    return hd


def section_rows(L: Layout, anchors, checks: dict) -> tuple[float, float]:
    """Default log-section rows: the depth-label lattice extent +- one label spacing (excludes
    repeat sections; junk labels dropped by OCR move the top to the first kept label)."""
    lr = L.label_rows
    sp = float(np.median(np.diff(lr)))
    if checks.get("n_ocr_dropped") and anchors:
        lo_a, hi_a = min(a[0] for a in anchors), max(a[0] for a in anchors)
        lr = [r for r in lr if lo_a - sp / 2 <= r <= hi_a] or lr
    return max(L.probe_row, lr[0] - sp), min(L.ink.shape[0], lr[-1] + sp)


def clip_to_null(v: np.ndarray, x: np.ndarray, width: float, wraps=(), spans=(), edge: float | None = None,
                 min_len: int = 3) -> np.ndarray:
    """Clipping rule: where the trace runs flat along a track edge (the curve is clipped by the fixed
    scale and no backup curve carries it), the value is unknown, so write NaN for those samples.
    Samples inside ``wraps`` (sample indices or (a, b) spans) and backup ``spans`` keep their values;
    edge runs shorter than ``min_len`` samples (a curve touching the edge in passing) are kept."""
    v = np.array(v, float); x = np.asarray(x, float)
    e = float(edge if edge is not None else max(3.0, 0.01 * width))
    at_edge = (x <= e) | (x >= width - 1 - e)
    keep = np.zeros(len(v), bool)
    for w in list(wraps) + list(spans):
        if isinstance(w, (tuple, list)) and len(w) == 2:
            keep[int(w[0]):int(w[1])] = True
        else:
            keep[int(w)] = True
    m = at_edge & ~keep
    p = np.r_[0, m.astype(np.int8), 0]; d = np.diff(p)
    for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
        if b - a >= min_len:
            v[a:b] = np.nan
    return v


def trace_to_values(pan: np.ndarray, T: dict, width: int, scale, scale_type: str = "linear", backup=None,
                    wrap_side: str = "right", use_hatch: bool = True, also_detect: bool = False,
                    wrap_tol_div: float | None = None):
    """Panel trace -> curve values on the main scale, unwrapped onto the ``backup`` scale where the
    curve leaves the track. Returns (values, wraps). Used by :func:`digitize_curve` and the
    assisted editor after each re-trace. Rows the tracer itself followed over the edge (``T["wrapped"]``)
    are read on the backup scale; ``also_detect`` (with a backup scale) also reads the wraps found
    from the off-scale rows and hatching, as without the tracer's wrap. ``wrap_tol_div``: how far
    (in small grid divisions, 1/10 of the track; default :data:`curve_tracing.WRAP_TOL_DIV`, 0.5)
    the two sides of an edge crossing may differ before the wrapped stretch is taken as the wrong
    line (:func:`curve_tracing.wrap_continuity`)."""
    from pylogdigitizer.curve_tracing import WRAP_TOL_DIV, apply_off_ink_null, follow_ink, wrap_continuity
    if wrap_tol_div is None:
        wrap_tol_div = WRAP_TOL_DIV
    apply_off_ink_null(T)
    if T.get("wrapped") is not None and np.any(T["wrapped"]):
        # wrapped rows: follow their own ink as a path too (labelled backup), then check that each
        # edge crossing joins the main-scale curve within wrap_tol_div small divisions (else null)
        side = (T.get("params") or {}).get("wrap") or wrap_side
        if T.get("traced_panel") is not None:
            tp = np.asarray(T["traced_panel"], bool)
            pk = np.asarray(pan) > (0 if np.asarray(pan).dtype == bool or np.max(pan) <= 1 else 20)
            ruled = pk.mean(axis=1) >= 0.35 if pk.shape == tp.shape else None
            # wrapped ink is the same curve on the backup scale: do not apply style scores
            T.update(follow_ink(T, tp, rows_mask=np.asarray(T["wrapped"], bool), ruled=ruled,
                                style=False, style_p=None))
        T.update(wrap_continuity(T, width, side, tol_div=wrap_tol_div))

    def _nan_paper(v):
        if T.get("null") is None:
            return v
        v = np.asarray(v, float).copy()
        n = min(len(v), len(T["null"]))
        v[:n] = np.where(np.asarray(T["null"], bool)[:n], np.nan, v[:n])
        return v

    mk = sc.log_scale if scale_type == "log" else sc.linear_scale
    v = mk(0, width, *scale)(T["x"])
    wr = []
    if T.get("wrapped") is not None and np.any(T["wrapped"]) and not (also_detect and backup is not None):
        # the tracer followed the curve over the edge (trace_track wrap=...): read those rows on the
        # backup scale (the next track width when none is given)
        from pylogdigitizer.scale_wraparound import default_backup
        bk = backup or default_backup(dict(left=scale[0], right=scale[1], scale_type=scale_type))
        m = np.asarray(T["wrapped"], bool)
        v = np.where(m, mk(0, width, *bk)(T["x"]), v)
        return _nan_paper(v), sw.detect_wraps(m, 1)
    if backup is not None:
        if not use_hatch and T.get("pad", 0) > 0 and "path_padded" in T:
            ncol = T["cost"].shape[1]; pad = T["pad"]
            off = (T["path_padded"] >= ncol - pad) if wrap_side == "right" else (T["path_padded"] < pad)
        else:
            off = T["off_right"] if wrap_side == "right" else T["off_left"]
        from_left = wrap_side == "right"     # backup curve re-enters from the opposite edge
        if use_hatch:
            hr_key = ("_hatch_rows", T["fy"], bool(from_left))
            if T.get("_hatch_rows_key") != hr_key or "_hatch_rows" not in T:
                T["_hatch_rows"] = sw.hatch_rows(pan, T["fy"], from_left=from_left)
                T["_hatch_rows_key"] = hr_key
            off = off | T["_hatch_rows"]
        wr = sw.detect_wraps(off, 3)
        bk = sw.backup_values_from_panel(pan, np.arange(len(v)), T["fy"], wr, mk(0, width, *backup),
                                         from_left=from_left, use_hatch=use_hatch,
                                         edge_pad=3.0 if use_hatch else 0.0)
        v = sw.unwrap(v, wr, bk)
        # stretches where the tracer itself followed the backup trace (edge-to-edge jumps): value it
        # on the backup scale directly
        oo = oi = None
        if T.get("pad", 0) > 0 and "path_padded" in T:
            ncol = T["cost"].shape[1]; pad = T["pad"]
            oo, oi = T["path_padded"] >= ncol - pad, T["path_padded"] < pad
        fw = sw.edge_jump_wraps(T["x"], width, wrap_side, off_out=oo, off_in=oi)
        if fw:
            bs = mk(0, width, *backup)(T["x"])
            for a, b in fw:
                v[a:b] = bs[a:b]
            wr = sorted(set(wr) | set(fw))
        if T.get("wrapped") is not None and np.any(T["wrapped"]):
            # rows where the tracer itself followed the curve over the edge (trace_track wrap=...)
            m = np.asarray(T["wrapped"], bool)
            v = np.where(m, mk(0, width, *backup)(T["x"]), v)
            wr = sorted(set(wr) | set(sw.detect_wraps(m, 1)))
    return _nan_paper(v), wr


def propose_header(path, layout: Layout | None = None, **kw) -> dict:
    """OCR the track headers and return curve/unit/scale PROPOSALS (header_ocr.propose_header).
    Nothing is applied: review the proposals, then pass a confirmed one through
    :func:`digitize_kwargs_from_proposal` into :func:`digitize_curve`."""
    from pylogdigitizer import header_ocr
    return header_ocr.propose_header(path, layout=layout, **kw)


def digitize_kwargs_from_proposal(proposal: dict, confirmed: bool = False, **overrides) -> dict:
    """Turn ONE header_ocr curve proposal into ``digitize_curve`` keyword arguments
    (track, scale, scale_type, backup, wrap_side). Proposals are never applied implicitly: this
    raises unless ``confirmed=True`` (the caller asserts a human checked the values; the error
    message lists the fields flagged ``needs_review``). ``overrides`` (e.g. scale=(0, 150)) replace
    proposed values."""
    f = {k: proposal[k] for k in ("scale_left", "scale_right", "scale_type", "backup")}
    out = dict(track=proposal["track"], scale_type=f["scale_type"]["value"])
    if f["scale_left"]["value"] is not None:
        out["scale"] = (f["scale_left"]["value"], f["scale_right"]["value"])
    if f["backup"]["value"] is not None:
        out["backup"] = tuple(f["backup"]["value"])
    if _norm_scale_frac(proposal.get("scale_frac")):
        out["scale_frac"] = _norm_scale_frac(proposal.get("scale_frac"))
    out.update(overrides)
    review = [k for k in ("mnemonic", "scale_left", "scale_right", "scale_type", "backup")
              if proposal[k]["needs_review"] and not ({"scale_left": "scale", "scale_right": "scale"}.get(k, k)
                                                      in overrides)]
    if "scale" not in out:
        raise ValueError("proposal has no scale; pass scale=(left, right)")
    if not confirmed:
        raise ValueError(f"header proposal not confirmed (fields flagged for review: {review or 'none'}); "
                         "check the values and pass confirmed=True")
    if out.get("backup") is not None and "wrap_side" not in out:
        l, r = out["scale"]; bl, br = out["backup"]
        out["wrap_side"] = "right" if abs(bl - r) <= abs(br - l) else "left"
    return out


# --------------------------------------------------------------------------- colour-scan helpers
def prepare_color_scan(path, palette: dict | None = None, **suggest_kw) -> dict:
    """Load a colour scan, suggest or apply a palette, classify, and build the black-ink base.

    Returns dict(rgb, palette, labels, names, body_rows, base). ``palette`` if given is used
    as-is (manual palette via the API); otherwise :func:`scan_color.suggest_palette` proposes one.
    """
    from pylogdigitizer.scan_io import load_rgb
    from pylogdigitizer.scan_color import suggest_palette, classify_colors, find_log_body
    from pylogdigitizer.curve_ink import make_base_ink
    rgb = load_rgb(path)
    pal = dict(palette) if palette else suggest_palette(rgb, **suggest_kw)
    labels, names = classify_colors(rgb, pal)
    body = find_log_body(labels, names)
    base = make_base_ink(labels, names, body)
    return dict(rgb=rgb, palette=pal, labels=labels, names=names, body_rows=body, base=base)


def trace_wraps(s, jump: float = 0.35, edge: float = 0.08, near_ft: float = 1.5) -> tuple:
    """Wrap-arounds the trace of session ``s`` followed: it left the main curve towards the wrap
    edge, jumped across to the backup curve near the opposite edge, followed it, then jumped back.

    Returns ``(wraps [(a, b)] in trace samples, connector mask)``.
    """
    T = s.T
    if T is None or "cost" not in T or "path_padded" not in T:
        return [], np.zeros(0, bool)
    n = len(T["x"])
    cost, pp = T["cost"], np.asarray(T["path_padded"])
    on = (cost[np.arange(n), pp] < 0.5) & ~(T["off_left"] | T["off_right"])
    xs = np.asarray(T["x"], float) / float(s.width)
    right_side = (s.scale.get("wrap_side") or "right") == "right"
    if not right_side:
        xs = 1.0 - xs
    ncol, pad = cost.shape[1], int(T["pad"])
    inner = cost[:, pad:ncol - pad] < 0.5
    w = inner.shape[1]
    e0, e1 = max(1, int(round(0.015 * w))), max(2, int(round(edge * w)))
    ink_l, ink_r = inner[:, e0:e1].any(axis=1), inner[:, w - e1:w - e0].any(axis=1)
    if not right_side:
        ink_l, ink_r = ink_r, ink_l
    k = max(2, int(round(near_ft * (s.dm.px_per_ft if s.dm is not None else 20) / T["fy"])))

    def near(m, p, q):
        return bool(m[max(0, p - k):min(n, q + k + 1)].any())

    idx = np.flatnonzero(on)
    conn = np.zeros(n, bool)

    def across_paper(p, q):
        if q - p > 1:
            return True
        lo, hi = sorted((int(pp[p]), int(pp[q])))
        return float((np.minimum(cost[p, lo:hi + 1], cost[q, lo:hi + 1]) >= 0.5).mean()) > 0.5

    wraps, a = [], None
    for p, q in zip(idx[:-1], idx[1:]):
        d = xs[q] - xs[p]
        if abs(d) < jump or not (near(ink_l, p, q) and near(ink_r, p, q)) or not across_paper(p, q):
            continue
        if a is None and d < 0 and xs[p] > 0.5 > xs[q]:
            a = int(q); conn[p + 1:q] = True
        elif a is not None and d > 0 and xs[p] < 0.5 < xs[q]:
            wraps.append((a, int(q))); conn[p + 1:q] = True; a = None
    return [(x, y) for x, y in wraps if y > x], conn


def apply_auto_backup(s, cv: dict, auto_backup: bool = True):
    """If the trace wraps and no backup scale is set, assume the next full track width.

    Sets ``s.errors['wrap_note']``. Does nothing when ``auto_backup`` is False or a backup is
    already set (other than recording the depths where the wrap was seen).
    """
    from pylogdigitizer.scale_wraparound import default_backup
    if s.T is None or s.dm is None:
        return s
    wr = list(s.wraps) if s.T.get("wrapped") is not None else trace_wraps(s)[0]
    if not wr:
        return s
    ft = ", ".join(f"{s.dm(s.T['rows'][a]):.0f}-{s.dm(s.T['rows'][b - 1]):.0f}" for a, b in wr[:8])
    if s.scale.get("backup"):
        s.errors["wrap_note"] = f"wraps onto the backup scale {s.scale['backup']} at {ft} ft"
    elif auto_backup:
        bk = default_backup(cv)
        s.set_scale(s.scale["left"], s.scale["right"], s.scale["type"], backup=bk,
                    wrap_side=s.scale.get("wrap_side") or "right", use_hatch=False)
        s.errors["wrap_note"] = (f"wraps around at {ft} ft - backup scale {bk[0]:g}-{bk[1]:g} assumed "
                                 "(give 'backup' if the print uses another)")
    return s


def open_color_curve(tif, cv: dict, well: str, trace_kw: dict, edge_px: int = 6, depth_range=None,
                     first_depth=None, label_interval=None, x_range=None, auto_backup: bool = True,
                     las_path=None, layout: Layout | None = None, skip_empty: bool = True, bridge_text: bool = False):
    """AssistedSession for one colour-isolated working image: layout + depth + auto trace.

    ``x_range`` is the track's (left, right) x on the original sheet. If the session finds a
    different width on this working image (a thick curve can look like a track border), the
    given position is used as a box section and a note goes to ``s.errors``.
    ``auto_backup``: when the trace wraps and ``cv`` has no backup, assume the next full
    track width (:func:`scale_wraparound.default_backup`).
    ``las_path`` is the paired reference LAS used by :meth:`AssistedSession.qc`.
    ``skip_empty`` is passed to :meth:`AssistedSession.auto_trace` (gaps left as NaN).
    ``layout``: the sheet's own layout (the working image is cut from its ink). Used when no track
    layout is found on the working image itself (on a straightened scan a thickened straight curve
    can look like a track border).
    ``cv['use_hatch']`` (default False) reads hatched off-scale fills as on the black-ink path.
    bridge_text: the first trace joins the curve across text lying on it (text_over_curve).
    Track-edge columns are excluded (``edge_px``) so the tracer cannot hug a thick
    printed border — without that the path collapses to a constant edge value.
    """
    from pylogdigitizer.assisted_tracing import AssistedSession
    s = AssistedSession(str(tif), curve=cv["name"], well=well, track=cv.get("track", "track1"),
                        scale=(float(cv["left"]), float(cv["right"])), scale_type=cv.get("scale_type", "linear"),
                        backup=cv.get("backup"), wrap_side=cv.get("wrap_side", "right"),
                        use_hatch=bool(cv.get("use_hatch", False)),
                        first_depth=first_depth, label_interval=label_interval, trace_kw=dict(trace_kw),
                        las_path=las_path, bridge_text=bridge_text)
    s.open()
    if s.L is None and layout is not None and layout.ink.shape == s.ink.shape:
        from dataclasses import replace
        s.L = replace(layout, ink=s.ink); s.errors.pop("layout", None)
        s._auto_depth()
        if s.track in s.L.track_names:
            try:
                s.set_section(track=s.track)
            except Exception as e:
                s.errors["section"] = str(e)
    if s.pan is None and s.dm is None:
        return s
    box = None
    if x_range is not None:
        want = float(x_range[1]) - float(x_range[0])
        if s.pan is None or abs(s.width - want) > max(6.0, 0.03 * want):
            box = (float(x_range[0]), float(x_range[1]))
            s.errors["layout_note"] = (f"{cv.get('track', 'track')} found {s.width} px wide on this curve's image, "
                                       f"header says {want:.0f} px - used that position x = {box[0]:.0f}-{box[1]:.0f}")
    if box is not None or depth_range:
        rows = None if depth_range or s.section is None else tuple(s.section["rows"])
        try:
            s.set_section(track=cv.get("track", "track1"), box=box,
                          depth_range=tuple(depth_range) if depth_range else None, rows=rows)
            s.errors.pop("section", None)
        except Exception as e:
            s.errors["section"] = str(e)
            return s
    if s.pan is None:
        return s
    if edge_px:
        s.trace_kw["exclude_cols"] = [(0, edge_px), (s.width - edge_px, s.width + 2)]
    s.auto_trace(skip_empty=skip_empty)
    return apply_auto_backup(s, cv, auto_backup=auto_backup)


def _clip_edge(s) -> float:
    """Distance from a track edge (px) that counts as 'at the edge' for the clipping rule: the
    columns kept free of the trace at each edge (``exclude_cols``) plus 2 px, at least 1 % of
    the width (the trace cannot get closer than the excluded columns)."""
    e = max(3.0, 0.01 * s.width)
    for a, b in (s.trace_kw or {}).get("exclude_cols") or []:
        if a <= 0:
            e = max(e, float(b) + 2.0)
        elif b >= s.width:
            e = max(e, float(s.width - a) + 2.0)
    return e


def color_curve_values(s, null_offscale: bool = True, fill_backup=None):
    """(depth, value) of a traced colour-scan session.

    ``null_offscale``: where the trace runs flat along a track edge, write null instead of
    the edge value. With a backup scale, stretches where the trace followed the wrapped
    curve (:func:`trace_wraps`) and the session's ``backup_intervals`` are read on the
    backup scale. ``fill_backup`` (from :func:`scale_wraparound.fill_backups`): where a
    wrap is shaded, the backup value is read at the end of the shading (most reliable).
    Using a fill attribution always sets ``s.errors['backup_review']``.
    With ``use_hatch`` set on the session, its own values (hatch-aware backup reading) are used.
    """
    from pylogdigitizer import scale_calibration as sc
    R = s.result()
    x = np.asarray(R["x_panel"], float)
    if not s.scale.get("backup") or s.scale.get("use_hatch"):
        # no backup, or hatched off-scale fills: the session values already carry the backup reading
        v = np.asarray(R["value"], float)
        if null_offscale:
            v = clip_to_null(v, x, s.width, s.wraps, edge=_clip_edge(s))
        return np.asarray(R["depth"], float), v
    mk = sc.log_scale if s.scale["type"] == "log" else sc.linear_scale
    v = mk(0, s.width, s.scale["left"], s.scale["right"])(x)
    bk = mk(0, s.width, *s.scale["backup"])(x)
    if s.T.get("wrapped") is not None:        # the tracer followed the wraps itself (trace_track wrap=...)
        wr, conn = list(s.wraps), np.zeros(0, bool)
        bk = np.where(np.isfinite(R["value"]), R["value"], bk)
    else:
        wr, conn = trace_wraps(s)
    rows = np.asarray(R["rows"], float)
    for r0, r1 in getattr(s, "backup_intervals", []) or []:
        idx = np.flatnonzero((rows >= r0) & (rows <= r1))
        if len(idx):
            wr = wr + [(int(idx[0]), int(idx[-1]) + 1)]
    for a, b in wr:
        v[a:b] = bk[a:b]
    if null_offscale:
        v = clip_to_null(v, x, s.width, wr, edge=_clip_edge(s))
    if len(conn):
        v[conn[:len(v)]] = np.nan
    if fill_backup is not None:
        fr, fxs = (np.asarray(a_, float) for a_ in fill_backup[:2])
        k = np.clip(np.round(rows - fr[0]).astype(int), 0, len(fr) - 1)
        xf = np.where((rows >= fr[0]) & (rows <= fr[-1]), fxs[k], np.nan)
        m = np.isfinite(xf)
        if m.any():
            v[m] = mk(0, s.width, *s.scale["backup"])(np.asarray(s.sheet_to_panel(rows[m], xf[m] + 1.0), float))
            kk = max(2, int(round(1.5 * (s.dm.px_per_ft if s.dm is not None else 20) / s.T["fy"])))
            near = np.convolve(m.astype(float), np.ones(2 * kk + 1), "same") > 0
            edge_side = x / s.width < 0.25 if (s.scale.get("wrap_side") or "right") == "right" else x / s.width > 0.75
            tail = near & ~m & edge_side
            v[tail] = bk[tail]
        s.errors["backup_review"] = ("shaded fill used to read the backup scale — review this "
                                     "attribution before trusting the off-scale values")
    if s.T.get("null") is not None:             # "no curve here" stretches (curve_tracing.refine_trace)
        v = np.where(np.asarray(s.T["null"], bool)[:len(v)], np.nan, v)
    if getattr(s, "marks", None):               # rows marked by hand (wrapped / no curve): the session's values
        sv = np.asarray(R["value"], float); rows = np.asarray(R["rows"], float)
        for a, b, _ in s.marks:
            m = (rows >= a) & (rows <= b)
            v[m] = sv[m]
    return np.asarray(R["depth"], float), v



def trace_separately(curves: list, paper_jump: float = 1.0, tol: float = 6.0, min_ft: float = 5.0,
                     ride_share: float = 0.5) -> list:
    """The line-style curves of one track (``curves``: dicts with ``name``, ``s`` = session, ``review``),
    each traced on its own, then checked against each other row by row.

    1. Each curve is traced alone on its own line style, and hopping sideways over blank paper costs
       ``paper_jump`` per paper cell (moving along ink stays cheap), so a curve stays on its own line.
    2. Two traces that change sides with no meeting on ink in between (a swap): that stretch is
       switched back. Where they meet on ink (a real crossing) both are kept.
    3. Two traces on the same ink for at least ``min_ft``: the line goes to the curve whose line style
       matches better over the whole continuous line (not just the shared stretch); the other is
       traced again on that stretch only, avoiding it. Still shared after that: flagged for review.
    4. A curve that sits on another curve's ink on more than ``ride_share`` of its rows (and so has
       little ink of its own) is left out; a short note is returned so the app can say so.
    All sessions must cover the same track rows (same panel). Returns notes (and may set ``drop``)."""
    from pylogdigitizer.curve_tracing import _style_mask
    cs = [c for c in curves if c["s"].pan is not None]
    if len(cs) < 2 or len({(tuple(c["s"].section["rows"]), c["s"].pan.shape) for c in cs}) != 1:
        return []
    for c in cs:
        c["s"].trace_kw.pop("avoid_paths", None)
        c["s"].trace_kw["paper_jump"] = paper_jump
        c["s"].auto_trace()
    T0 = cs[0]["s"].T; n = len(T0["x"]); W = cs[0]["s"].pan.shape[1]
    clean = T0.get("traced_panel")
    ppf = cs[0]["s"].dm.px_per_ft if cs[0]["s"].dm is not None else 3.0
    min_rows = max(3, int(min_ft * ppf / float(T0.get("fy", 1) or 1)))
    rr = np.clip((np.asarray(T0["rows"], float) - T0["row0"]).astype(int), 0, (clean.shape[0] - 1) if clean is not None else 0)
    masks = {id(c): (_style_mask(clean, c["s"].trace_kw.get("prefer_style")) if clean is not None
                     and c["s"].trace_kw.get("prefer_style") else None) for c in cs}
    notes, moves, shared = {}, {}, {}

    def span(st):                                         # depth stretches, top down
        return ", ".join(f"{a:.0f}-{b:.0f}" for a, b in sorted(set(st)))

    def note(text, a, b):                                 # one note per kind and pair, stretches listed
        notes.setdefault(text, []).append((ft(a), ft(b - 1)))

    def flag(c, o_, a, b):                                # shared stretch, one review line per pair
        shared.setdefault((id(c), o_["name"]), (c, []))[1].append((ft(a), ft(b - 1)))

    def xs(c):
        T = c["s"].T; x = np.asarray(T["x"], float).copy()
        bad = np.asarray(T.get("off_left", np.zeros(n, bool)), bool) | np.asarray(T.get("off_right", np.zeros(n, bool)), bool)
        if T.get("null") is not None:
            bad |= np.asarray(T["null"], bool)
        x[bad] = np.nan
        return x

    def row_arrays(T):
        return [k for k, v in T.items() if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n and k != "rows"]

    def ft(i):
        return float(cs[0]["s"].dm(T0["rows"][min(i, n - 1)])) if cs[0]["s"].dm is not None else float(i)

    def vote(c, x, a, b):
        m = masks[id(c)]
        if m is None or clean is None:
            return 0.0
        xi = np.clip(np.round(x[a:b]).astype(int), 0, m.shape[1] - 1); ok = np.isfinite(x[a:b])
        return float(m[rr[a:b][ok], xi[ok]].mean()) if ok.any() else 0.0

    def runs(mask):
        e = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask, np.int8), 0]))
        return [(int(a), int(b)) for a, b in zip(e[::2], e[1::2])]

    for i in range(len(cs)):
        for j in range(i + 1, len(cs)):
            A, B = cs[i], cs[j]
            # 2. swaps: sides changed with no meeting on ink in between
            xa, xb = xs(A), xs(B); d = xa - xb
            o = np.where(np.isfinite(d), np.sign(d) * (np.abs(d) > tol), 0)
            M = np.sign(np.sum(o))
            if M != 0:
                for a, b in runs(o == -M):
                    before, after = o[a - 1] if a > 0 else 0, o[b] if b < n else 0
                    if before == M and after == M and b - a >= min_rows:   # jumped past each other
                        TA, TB = A["s"].T, B["s"].T
                        for k in set(row_arrays(TA)) & set(row_arrays(TB)):
                            va, vb = TA[k][a:b].copy(), TB[k][a:b].copy()
                            if va.shape == vb.shape:
                                TA[k][a:b], TB[k][a:b] = vb, va
                        note(f"{A['name']} / {B['name']}: lines swapped back at", a, b)
            # 3. shared ink: decide who owns each long shared stretch
            xa, xb = xs(A), xs(B)
            for a, b in runs(np.abs(xa - xb) <= tol):
                if b - a < min_rows:
                    continue                                  # a crossing: both keep it
                line = xa.copy(); lo, hi = a, b               # the whole continuous line around it,
                for step_, i0 in ((-1, a - 1), (1, b)):       # followed on whichever trace stays on it
                    r = i0
                    while 0 <= r < n:
                        cand = [v for v in (xa[r], xb[r]) if np.isfinite(v) and abs(v - line[r - step_]) < 0.2 * W]
                        if not cand:
                            break
                        line[r] = min(cand, key=lambda v: abs(v - line[r - step_])); r += step_
                    if step_ < 0:
                        lo = r + 1
                    else:
                        hi = r
                va, vb = vote(A, line, lo, hi), vote(B, line, lo, hi)
                if abs(va - vb) < 0.05:
                    flag(A, B, a, b); flag(B, A, a, b)
                    continue
                own, los = (A, B) if va > vb else (B, A)
                moves.setdefault(id(los), (los, []))[1].append((own, a, b))
    # the losing curve is traced again once, avoiding the owners on those stretches only
    for los, lst in moves.values():
        s = los["s"]; avoid = []
        for own in {id(o_): o_ for o_, _, _ in lst}.values():
            pth = np.asarray(own["s"].T["path"], float).copy()
            if len(pth) != n:
                continue
            keep = np.zeros(n, bool)
            for o_, a, b in lst:
                if o_ is own:
                    keep[max(0, a - min_rows):min(n, b + min_rows)] = True
            pth[~keep] = -1e6
            avoid.append(pth)
        if not avoid:
            continue
        kw0 = dict(s.trace_kw)
        s.trace_kw.update(avoid_paths=avoid, avoid_cost=0.97, offscale_cost=max(0.98, float(kw0.get("offscale_cost") or 0)))
        old = s.T
        try:
            s.auto_trace()
        finally:
            s.trace_kw.clear(); s.trace_kw.update(kw0)
        new = s.T; s.T = old
        xo, xn = np.asarray(old["x"], float), np.asarray(new["x"], float)
        for o_, a, b in lst:
            while a > 0 and not abs(xn[a - 1] - xo[a - 1]) <= tol:    # widen to where old and new meet
                a -= 1
            while b < n and not abs(xn[b] - xo[b]) <= tol:
                b += 1
            for k in set(row_arrays(old)) & set(row_arrays(new)):
                if old[k].shape == new[k].shape:
                    old[k][a:b] = new[k][a:b]
        s._update_values()
        xl = xs(los)
        for o_, a, b in lst:
            if np.mean(np.abs(xl[a:b] - xs(o_)[a:b]) <= tol) > 0.5:
                flag(los, o_, a, b)
            else:
                note(f"{los['name']} moved off {o_['name']}'s line at", a, b)
    for c in cs:
        c["s"]._update_values()
    for (_, other), (c, st) in shared.items():
        c["review"].append(f"shares ink with {other} at {span(st)} ft")
    # 4. riding other traces: the curve most often on the others' lines
    X = {id(c): xs(c) for c in cs}; share = {}
    for c in cs:
        x = X[id(c)]; ok = np.isfinite(x)
        on = np.zeros(n, bool)
        for o_ in cs:
            if o_ is not c:
                on |= np.abs(x - X[id(o_)]) <= tol
        share[id(c)] = float(on[ok].mean()) if ok.any() else 0.0
    c = max(cs, key=lambda c: share[id(c)])
    out = [f"{k} {span(v)} ft" for k, v in notes.items()]
    if share[id(c)] > ride_share:
        c["drop"] = (f"{c['name']} was left out: it mostly followed other curves' lines "
                     f"({100 * share[id(c)]:.0f}% of rows) and had little ink of its own.")
        out.append(c["drop"])
    return out


def _drop_note(left: list, cs: list, K: int, cue: str) -> list:
    """Mark the curves left without a line as dropped, with one plain note for the track."""
    if not left:
        return []
    trk = cs[0].get("track", "this track")
    extra = len(cs) - K
    pl = lambda k, one, many: one if k == 1 else many
    match = f" and each curve was matched to the line whose {cue} fits it best" if K > 1 else ""
    msg = (f"{trk}: the header lists {K} {pl(K, 'curve', 'curves')} here, so {K} {pl(K, 'line was', 'lines were')} "
           f"traced{match}. {extra} other {pl(extra, cue + ' found here was', cue + 's found here were')} "
           f"not kept as {pl(extra, 'a separate curve', 'separate curves')}.")
    for c in left:
        c["drop"] = msg
    return [msg]


def _finite_end(v):
    """A numeric scale end, or None when the end is missing or not finite."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if (f == f and abs(f) != float("inf")) else None  # NaN / inf -> None


def _scale_ends(c: dict):
    """Finite left/right ends from the curve dict or its session scale; None if unknown."""
    l, r = c.get("left"), c.get("right")
    sc = getattr(c.get("s"), "scale", None) or {}
    if _finite_end(l) is None:
        l = sc.get("left")
    if _finite_end(r) is None:
        r = sc.get("right")
    return _finite_end(l), _finite_end(r)


def _is_zero(v) -> bool:
    return v is not None and abs(v) <= 1e-6


def _scale_line_constraints(curves: list, n_lines: int) -> dict:
    """Pin a curve to the edge line when exactly one curve has 0 at that end of its scale.

    Two curves on one track often share a printed 0-at-the-edge scale with a second curve
    that does not (0 on the right vs. an open or infinite end). Style vote alone can then
    put the header names on the wrong lines. Conflicts (two curves claiming the same line,
    or one curve claiming both edges) return no constraint so the style vote stands.
    """
    if n_lines < 2:
        return {}
    hug_r, hug_l = [], []
    for i, c in enumerate(curves):
        l, r = _scale_ends(c)
        if _is_zero(r) and l is not None and not _is_zero(l):
            hug_r.append(i)
        if _is_zero(l) and r is not None and not _is_zero(r):
            hug_l.append(i)
    cons = {}
    if len(hug_r) == 1:
        cons[hug_r[0]] = n_lines - 1
    if len(hug_l) == 1:
        i = hug_l[0]
        if i in cons:          # the same curve cannot sit on both edges
            return {}
        cons[i] = 0
    if len(set(cons.values())) != len(cons):
        return {}
    return cons


def _norm_scale_frac(frac) -> list[float] | None:
    """A confirmed [left, right] fraction of the track, or None when it is missing or the whole track."""
    if frac is None or frac is False:
        return None
    try:
        lo, hi = float(frac[0]), float(frac[1])
    except (TypeError, ValueError, IndexError):
        return None
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return None
    lo, hi = (lo, hi) if lo <= hi else (hi, lo)
    lo, hi = max(0.0, min(1.0, lo)), max(0.0, min(1.0, hi))
    if hi - lo < 0.08 or hi - lo > 0.85:
        return None
    return [lo, hi]


def _curve_scale_frac(c: dict) -> list[float] | None:
    """Window from the curve dict or its session; None when the curve uses the whole track."""
    fr = c.get("scale_frac")
    if fr is None:
        sc = getattr(c.get("s"), "scale", None) or {}
        fr = sc.get("frac")
    return _norm_scale_frac(fr)


def _frac_bounds(width: float, frac, overshoot: float = 0.03) -> tuple[float, float]:
    """Panel-x window from a track fraction, with a small overshoot at each end."""
    lo, hi = frac
    pad = float(overshoot) * float(width)
    return max(0.0, lo * width - pad), min(float(width) - 1.0, hi * width + pad)


def _curve_object_labels(clean: np.ndarray, join_px: int = 21, style_masks=None) -> np.ndarray:
    """Label grid-removed curve ink as objects: a short vertical close joins dashes and
    depth-line cuts, then each connected piece (optionally split by line style or colour
    first) gets its own id. Returns an int label image, 0 = no ink."""
    import cv2
    clean = np.asarray(clean, bool)
    labels = np.zeros(clean.shape, np.int32)
    groups = list(style_masks) if style_masks else [clean]
    k = max(1, int(join_px))
    kern = np.ones((k, 1), np.uint8)
    nid = 1
    for m in groups:
        m = np.asarray(m, bool) & clean
        if not m.any():
            continue
        closed = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, kern)
        _, lab = cv2.connectedComponents(closed, connectivity=8)
        for i in range(1, int(lab.max()) + 1):
            pix = (lab == i) & m
            if pix.any():
                labels[pix] = nid
                nid += 1
    return labels


def _prefer_objects(labels: np.ndarray, x, rr, min_share: float = 0.05) -> np.ndarray | None:
    """Soft prefer-mask: objects this trace already sits on (never a hard exclusion)."""
    x = np.asarray(x, float)
    W = labels.shape[1]
    ok = np.isfinite(x)
    if not ok.any():
        return None
    xi = np.clip(np.round(x[ok]).astype(int), 0, W - 1)
    ids, counts = np.unique(labels[np.asarray(rr)[ok], xi], return_counts=True)
    keep_c = (ids > 0)
    ids, counts = ids[keep_c], counts[keep_c]
    if not len(ids):
        return None
    thresh = max(3, min_share * float(counts.sum()))
    keep = ids[counts >= thresh]
    if not len(keep):
        keep = np.array([ids[int(np.argmax(counts))]])
    return np.isin(labels, keep)


def trace_by_lines(curves: list, n_lines: int | None = None, paper_jump: float = 1.0, tol: float = 6.0,
                   min_ft: float = 5.0, gap_frac: float = 0.03, use_gap: bool = True, use_guard: bool = True,
                   use_local: bool = True, object_guide: bool = False, object_join_px: int | None = None) -> list:
    """The curves of one track picked by line, not by line style (or colour).

    ``curves``: dicts with ``name``, ``cls`` (style or colour class), ``header`` (set when the name
    comes from the printed header) and ``s`` (session; all on the same track panel).

    1. Seed: as many lines as the header names curves in this track (``n_lines``; else one per curve)
       are found on the ink, each one avoiding the lines found before it, with no style preference.
    2. The lines are put in order left to right and each is traced again between its neighbours, so
       two lines never cross (they may touch on shared ink). Short gaps along a line (dashes, dots)
       are not paper here (``gap_frac``, the line is known).
    3. Guard: a straight stretch with no ink of its own (a ride along an erased grid column) and a
       sideways chord over blank paper are left out (null) instead of drawn.
    4. Each curve gets the line whose ink best matches its style (or colour): a soft vote.
    5. Local re-trace: where a line is still off-scale or null for ``min_ft`` or more, or has no ink
       under it for a third of that (joined straight over a gap: a spike lying along a depth line,
       whose ink the grid removal took), it is traced again there only (no style, curve ink on depth lines kept); the new stretch is used only if it
       is on ink and on no other line.
    6. A curve pressed against a track edge (ink wider than the border line along a stretch where the
       outermost line is off or null) is traced along that edge. Spike-tip and gap-spike insertion
       is not used: no sample is moved to a far sideways tip. A point is either the tracer's
       position or NaN.
    7. A curve whose printed scale occupies only part of the track (``scale_frac``) is retraced
       inside that column window, with a small overshoot, intersected with its neighbour bounds.
       Going past the window is not wrap (wrap needs a backup). The trace is clipped to the window.
    8. Optional ``object_guide`` (off by default): grid-removed ink is split into objects
       (short vertical gaps closed, then style or colour) and the objects a line already
       sits on are a soft cost preference, never a hard exclusion.
    Curves left without a line are left out with one plain note per track. Returns notes."""
    import cv2, itertools
    from pylogdigitizer.curve_tracing import _style_mask
    cs = [c for c in curves if c["s"].pan is not None]
    if len(cs) < 2 or len({(tuple(c["s"].section["rows"]), c["s"].pan.shape) for c in cs}) != 1:
        return []
    hdr = [c for c in cs if c.get("header")]
    K = int(n_lines or len(hdr) or len(cs)); K = max(1, min(K, len(cs)))
    s0 = cs[0]["s"]
    colour = any(str(c.get("kind", "")).startswith("color") for c in cs)
    if colour:
        # colour scan: each curve's working image holds only its colour, so its trace already sits on
        # one line and the colour says which curve it is. Same seeding count (the header); the
        # black-and-white steps are not used: colour curves may cross (no bounds), a straight in-gauge
        # curve is real (no guard), and spike tips were tried on colour and lowered the scores.
        want = hdr[:K] if len(hdr) >= K else (hdr + sorted([c for c in cs if c not in hdr],
                                                            key=lambda c: -(c.get("coverage") or 0)))[:K]
        return _drop_note([c for c in cs if c not in want], cs, K, "colour")

    if K == 1 and len(hdr) == 1:
        # one curve named here: keep its own trace (hybrid, its line style preferred). Re-tracing a single
        # line with no style preference only loses the hybrid trace (MOBIL DT: r .984 -> .938)
        return _drop_note([c for c in cs if c is not hdr[0]], cs, 1, "line style")

    def run(**kw):
        kw0, T0 = dict(s0.trace_kw), s0.T
        s0.trace_kw.pop("avoid_paths", None)
        s0.trace_kw.update(prefer_style=None, paper_jump=paper_jump, **kw)
        try:
            s0.auto_trace(); return s0.T
        finally:
            from pylogdigitizer.memory_release import release_memory
            release_memory(1.0)
            s0.trace_kw.clear(); s0.trace_kw.update(kw0); s0.T = T0

    def off(T):
        n_ = len(T["x"]); b = np.zeros(n_, bool)
        for k in ("off_left", "off_right", "null"):
            if T.get(k) is not None:
                b |= np.asarray(T[k], bool)[:n_]
        return b

    def xs(T):
        return np.where(off(T), np.nan, np.asarray(T["x"], float))

    lines = []
    for i in range(K):                                   # 1. seeds
        lines.append(run(avoid_paths=[L["path"] for L in lines] or None, avoid_cost=0.99))
    n = len(lines[0]["x"])
    clean = np.asarray(lines[0].get("traced_panel"), bool) if lines[0].get("traced_panel") is not None else None
    T0 = lines[0]; rr = np.clip((np.asarray(T0["rows"], float) - T0["row0"]).astype(int), 0, (clean.shape[0] - 1) if clean is not None else 0)
    ink = cv2.dilate(clean.astype(np.uint8), np.ones((3, 5), np.uint8)).astype(bool) if clean is not None else None
    ppf = s0.dm.px_per_ft if s0.dm is not None else 3.0
    min_rows = max(3, int(min_ft * ppf / float(T0.get("fy", 1) or 1)))
    lines.sort(key=lambda T: np.nanmedian(xs(T)) if np.isfinite(xs(T)).any() else 1e9)

    def bounds(i, L):
        lo = xs(L[i - 1]) if i > 0 else None
        hi = xs(L[i + 1]) if i + 1 < len(L) else None
        return (lo, hi)

    def own(T):                                          # the ink runs a line sits on, row by row
        m = np.zeros(clean.shape, bool); x = xs(T)
        for i in np.flatnonzero(np.isfinite(x)):
            r, xi = rr[i], int(round(x[i])); row = ink[r]
            if not row[max(0, xi - 3):xi + 4].any():
                continue
            a = b = min(max(xi, 0), len(row) - 1)
            while a > 0 and row[a - 1]:
                a -= 1
            while b < len(row) - 1 and row[b + 1]:
                b += 1
            m[r, max(0, a - 3):b + 4] = True
        return m

    def taken(i, L):
        if clean is None:
            return None
        m = np.zeros(clean.shape, bool)
        for j, T in enumerate(L):
            if j != i:
                m |= own(T)
        return m

    if K > 1:                                            # 2. ordered, each between its neighbours
        for i in range(K):
            lines[i] = run(bounds=bounds(i, lines), avoid_mask=taken(i, lines), avoid_cost=0.99,
                           paper_gap_frac=gap_frac if use_gap else 0.0)

    def on_ink(x, a, b):
        if ink is None:
            return 1.0
        xi = np.clip(np.round(x[a:b]).astype(int), 0, ink.shape[1] - 1); ok = np.isfinite(x[a:b])
        return float(ink[rr[a:b][ok], xi[ok]].mean()) if ok.any() else 0.0

    def runs(mask):
        e = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask, np.int8), 0]))
        return [(int(a), int(b)) for a, b in zip(e[::2], e[1::2])]

    def guard(T):                                        # 3. no straight ride / chord without own ink
        if ink is None:
            return T
        x = np.asarray(T["x"], float); nul = np.asarray(T.get("null", np.zeros(n, bool)), bool).copy()
        o = off(T); W = ink.shape[1]
        xi = np.clip(np.round(np.nan_to_num(x)).astype(int), 0, W - 1)
        for a, b in runs(~ink[rr, xi] & ~o):           # no own ink under the line for min_ft or more
            if b - a >= min_rows:
                nul[a:b] = True
        wid = np.zeros(n, int)                           # width of the ink run under the line
        for i in np.flatnonzero(~o & ink[rr, xi]):
            row = clean[rr[i]]; a = b = xi[i]
            while a > 0 and row[a - 1]:
                a -= 1
            while b < W - 1 and row[b + 1]:
                b += 1
            wid[i] = b - a + 1 if row[xi[i]] else 0
        thin_straight = np.r_[np.abs(np.diff(x)) <= 1.0, False] & (wid > 0) & (wid <= 5) & ~o
        for a, b in runs(thin_straight):                 # a ride along a thin straight line (grid left-over)
            if b - a >= min_rows:
                nul[a:b] = True
        for i in np.flatnonzero(np.abs(np.diff(x)) > 0.15 * W):
            if o[i] or o[i + 1]:
                continue
            lo, hi = int(min(x[i], x[i + 1])), int(max(x[i], x[i + 1])) + 1
            r0_, r1_ = rr[i], rr[i + 1] + 1
            if ink[r0_:r1_, lo:hi].any(axis=0).mean() < 0.5:
                nul[i + 1] = True                        # the line is broken there, not drawn across
        T["null"] = nul
        return T

    if use_guard:
        lines = [guard(T) for T in lines]
    # 4. which curve is which line: 0-at-the-edge scale pins a unique curve to that edge;
    #    then style (or colour) vote, ties by left-to-right header order
    want = hdr if len(hdr) >= K else (hdr + sorted([c for c in cs if c not in hdr], key=lambda c: -(c.get("coverage") or 0)))[:K]
    masks = {id(c): (_style_mask(clean, c["cls"]) if clean is not None and c.get("cls") else None) for c in want}

    def vote(c, T):
        m = masks[id(c)]; x = xs(T); ok = np.isfinite(x)
        if m is None or not ok.any():
            return 0.0
        xi = np.clip(np.round(x[ok]).astype(int), 0, m.shape[1] - 1)
        return float(m[rr[ok], xi].mean())

    V = np.array([[vote(c, T) for T in lines] for c in want])
    perms = list(itertools.permutations(range(K)))
    cons = _scale_line_constraints(want, K)
    if cons:
        pinned = [p for p in perms if all(p[i] == j for i, j in cons.items())]
        if pinned:
            perms = pinned
    best = max(perms, key=lambda p: (round(sum(V[a, p[a]] for a in range(K)), 3),
                                     -sum(abs(a - p[a]) for a in range(K))))
    # 5. local re-trace on bad stretches only
    along = None
    if use_local and ink is not None:
        for i, T in enumerate(lines):
            xi_ = np.clip(np.round(np.nan_to_num(np.asarray(T["x"], float))).astype(int), 0, ink.shape[1] - 1)
            bare = ~ink[rr, xi_]                         # no ink under the line: joined straight over a gap
            bad = [(a, b) for a, b in runs(off(T)) if b - a >= min_rows]
            bad += [(a, b) for a, b in runs(bare & ~off(T)) if b - a >= max(3, min_rows // 3)]
            if not bad:
                continue
            N_ = run(bounds=bounds(i, lines), avoid_mask=taken(i, lines), avoid_cost=0.99, keep_along_lines=True,
                     paper_gap_frac=gap_frac if use_gap else 0.0)
            if use_guard:
                N_ = guard(N_)
            if N_.get("traced_panel") is not None:       # grid-free ink with depth-line ink kept
                along = cv2.dilate(np.asarray(N_["traced_panel"], bool).astype(np.uint8), np.ones((3, 5), np.uint8)).astype(bool)
            xn = xs(N_); oth = [xs(L) for j, L in enumerate(lines) if j != i]
            for a, b in bad:
                if not np.isfinite(xn[a:b]).mean() > 0.5:
                    continue
                if on_ink(xn, a, b) < 0.6 or any(np.nanmean(np.abs(xn[a:b] - ox[a:b]) <= tol) > 0.5 for ox in oth):
                    continue
                for k in [k for k, v in T.items() if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n and k != "rows"]:
                    if k in N_ and np.shape(N_[k]) == np.shape(T[k]):
                        T[k] = T[k].copy(); T[k][a:b] = N_[k][a:b]
    Wpan = float((clean.shape[1] if clean is not None else (ink.shape[1] if ink is not None else 0)) or 0)
    for a, c in enumerate(want):                         # 7. printed scale window (narrower than the track)
        fr = _curve_scale_frac(c)
        if fr is None or Wpan < 8:
            continue
        if c.get("s") is not None and (c["s"].trace_kw or {}).get("wrap"):
            continue                                     # wrap uses the other edge; do not clip it
        j = best[a]
        lo, hi = _frac_bounds(Wpan, fr)
        b_lo, b_hi = bounds(j, lines)
        lo_a = np.full(n, lo); hi_a = np.full(n, hi)
        if b_lo is not None:
            lo_a = np.fmax(lo_a, np.where(np.isfinite(b_lo), b_lo, lo))
        if b_hi is not None:
            hi_a = np.fmin(hi_a, np.where(np.isfinite(b_hi), b_hi, hi))
        N_ = run(bounds=(lo_a, hi_a), avoid_mask=taken(j, lines), avoid_cost=0.99,
                 paper_gap_frac=gap_frac if use_gap else 0.0)
        if use_guard:
            N_ = guard(N_)
        if np.isfinite(xs(N_)).mean() > 0.5:
            lines[j] = N_
    if object_guide and clean is not None:               # 8. soft object preference (never exclusion)
        from pylogdigitizer.curve_tracing import _style_mask as _sm
        style_masks = []
        for c in want:
            if c.get("cls"):
                m = _sm(clean, c["cls"])
                if m is not None and np.asarray(m).any():
                    style_masks.append(np.asarray(m, bool))
        join = object_join_px if object_join_px is not None else max(8, int(round(6.0 * ppf)))
        labs = _curve_object_labels(clean, join_px=join, style_masks=style_masks or None)
        for a, c in enumerate(want):
            j = best[a]
            pref = _prefer_objects(labs, xs(lines[j]), rr)
            if pref is None or pref.mean() < 1e-4:
                continue
            fr = _curve_scale_frac(c)
            if fr is not None and not (c.get("s") is not None and (c["s"].trace_kw or {}).get("wrap")):
                lo, hi = _frac_bounds(clean.shape[1], fr)
                b_lo, b_hi = bounds(j, lines)
                lo_a = np.full(n, lo); hi_a = np.full(n, hi)
                if b_lo is not None:
                    lo_a = np.fmax(lo_a, np.where(np.isfinite(b_lo), b_lo, lo))
                if b_hi is not None:
                    hi_a = np.fmin(hi_a, np.where(np.isfinite(b_hi), b_hi, hi))
                bnds = (lo_a, hi_a)
            else:
                bnds = bounds(j, lines)
            N_ = run(bounds=bnds, avoid_mask=taken(j, lines), avoid_cost=0.99, prefer=pref,
                     paper_gap_frac=gap_frac if use_gap else 0.0)
            if use_guard:
                N_ = guard(N_)
            if np.isfinite(xs(N_)).mean() > 0.5:
                lines[j] = N_
    if clean is not None:                                # 6. a curve pressed against a track edge
        pan = np.asarray(s0.pan, bool); W = pan.shape[1]
        def edge_run(side):                              # ink width touching that edge, per trace row
            P_ = pan[rr] if side == 0 else pan[rr, ::-1]
            first_paper = np.where(P_.any(axis=1), np.argmin(P_, axis=1), 0)
            first_paper[P_.all(axis=1)] = W
            return first_paper
        for side, j in ((0, 0), (1, len(lines) - 1)):
            wr = edge_run(side); ok = wr < W // 4        # depth lines: the whole row
            if not ok.any():
                continue
            bw = int(np.median(wr[ok]))                  # the border line itself
            T = lines[j]; o = off(T); x = np.asarray(T["x"], float).copy()
            for a_, b_ in runs(o):
                if b_ - a_ < min_rows:
                    continue
                seg = wr[a_:b_]; good = ok[a_:b_]
                if not good.any() or np.mean(seg[good] > bw) < 0.3:
                    continue
                xe = np.where(good, np.clip(seg, bw, W // 4), bw).astype(float)
                xe = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(xe, 2, mode="edge"), 5), axis=1)
                # (median of 5 rows: no single-row ticks at broken depth lines)
                x[a_:b_] = xe if side == 0 else W - 1 - xe
                for k in ("off_left", "off_right", "null"):
                    if T.get(k) is not None:
                        T[k] = np.asarray(T[k], bool).copy(); T[k][a_:b_] = False
            T["x"] = x
    # last 1-px pass after every re-trace (window, object guide, edge run): the flat-turn
    # tip rule uses the path as it stands now, and depth-line ink is only the piece on this
    # curve's body (never the whole ruled line)
    raw = np.asarray(s0.pan, bool) if getattr(s0, "pan", None) is not None else None
    # always the grid-free panel of this track, not a later retrace's traced_panel
    # (those can keep depth-line ink after a keep_along_lines retrace)
    clean_use = clean
    if raw is not None:
        from pylogdigitizer.separation import remove_straight_grid
        from pylogdigitizer.curve_tracing import _drop_border_strips
        clean_use = _drop_border_strips(remove_straight_grid(raw))
    elif clean_use is None and s0.T:
        clean_use = (s0.T or {}).get("traced_panel")
    if clean_use is not None and lines:
        ppf = ((s0.T or {}).get("params") or {}).get("px_per_ft") if s0.T else None
        gcols = (s0.T or {}).get("grid_cols", ()) if s0.T else ()
        for a in range(len(want)):
            j = int(best[a])
            T = lines[j]
            if T.get("traced_panel") is None:
                T = dict(T, traced_panel=clean_use)
            neigh = [lines[int(best[b])]["x"] for b in range(len(want)) if b != a]
            lines[j] = ct.refine_trace(T, clean_use, ppf, T.get("grid_cols", gcols),
                                       neighbour_x=neigh, raw=raw)
    for a, c in enumerate(want):                         # clip to the printed scale window
        fr = _curve_scale_frac(c)
        if fr is None or (c.get("s") is not None and (c["s"].trace_kw or {}).get("wrap")):
            continue
        Wclip = float((clean.shape[1] if clean is not None else ink.shape[1]) if (clean is not None or ink is not None) else Wpan)
        lo, hi = _frac_bounds(Wclip, fr)
        T = lines[best[a]]
        x = np.asarray(T["x"], float).copy()
        T["x"] = np.where(np.isfinite(x), np.clip(x, lo, hi), x)
    notes = []
    for a, c in enumerate(want):
        T = lines[best[a]]
        c["s"].T = {k: (v.copy() if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n else v) for k, v in T.items()}
        c["s"]._update_values()
        c["line_vote"] = round(float(V[a, best[a]]), 3)
    return notes + _drop_note([c for c in cs if c not in want], cs, K, "line style")
