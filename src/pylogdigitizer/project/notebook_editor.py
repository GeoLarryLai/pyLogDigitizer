# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Notebook trace editor: a light matplotlib editor for the remembered fixes of a well's .pld file.

It edits the same anchors as the browser app (see fix_link), so fixes made here show up there and the
other way round. Works in a notebook (`%matplotlib widget`, needs ipympl) and as a window:

    python -m pylogdigitizer.project.notebook_editor W1.pld [CURVE]

What you see: the track image the curve was traced on (when it is in the project's cache folder), the
traced curve as a dotted grey line (the old curve), the curve with your fixes (green where a fix changed
it), anchors (green = re-trace, blue = drag), void bands (grey) and wrap bands (purple). The strip on
the right is the whole section: click it to jump.

Mouse: left click = new anchor there (or select the anchor under the pointer), right click = delete the
anchor under the pointer, wheel = scroll up / down. In Void or Wrap mode, click the top and then the
bottom of the depth range.
Keys: a anchor mode, v void mode, w wrap mode, d delete the selected fix, z undo, y redo, n next QC spot.
Sliders and the method buttons change the SELECTED anchor only (each anchor keeps its own settings);
with nothing selected they set the settings of the next anchor.
Save & apply runs stages C, D and QC so the LAS and QC include the fixes. The curve shown is the curve stage C
writes: gaps filled per the fill level, then every fix applied (drag, void, re-trace and wrap marks).

The same class is the core of the browser editor (pylogdigitizer-editor): it needs no window and keeps only the opened
curve in memory.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import threading

import numpy as np

from .fix_link import panel_to_value, value_to_panel
from .pipeline import Progress, Project, apply_fixes, fill_traced_gaps, get_mask, load_traced_curve, panel_path
from .store import DEFAULT_SETTINGS

METHODS = ("retrace", "drag")


class TraceEditor:
    """Editor state and actions (usable without a window: tests call the methods directly)."""

    def __init__(self, pld, curve: str | None = None, window_ft: float = 120.0, progress=None, panel: bool = True):
        self.P = Project(pld, progress=progress); st = self.P.store; self.use_panel = panel
        self.queue = [c for c in st.list_curves() if st.has_array(f"B/{c['id']}/depth") and (curve is None or c["name"] == curve)]
        if not self.queue:
            self.P.close()
            raise ValueError("no traced curves in this project: run the stages up to B first")
        self.next_settings = dict(DEFAULT_SETTINGS); self.sel: int | None = None; self.mode = "anchor"
        self.window_ft = float(window_ft); self.pending_range: float | None = None; self.spot = -1
        self.fig = None; self.i = 0; self._cur = self._spots = self._clean = None
        self._lock = threading.RLock()
        self.load(0)

    # ------------------------------------------------------------------ data
    @property
    def store(self):
        return self.P.store

    def load(self, i: int) -> None:
        self.i = int(i) % len(self.queue); c = self.queue[self.i]; st = self.store; k = c["id"]
        self.key, self.name, self.info = k, c["name"], c["info"]
        self._cur = self._spots = self._clean = None           # only the opened curve is kept in memory
        self._retrace_cache: OrderedDict = OrderedDict()
        self._packed_masks: dict = {}
        self._others_cache: list | None = None
        self.d, self.v0, self.src0, per, self._ctx = load_traced_curve(st, k, self.info, with_mask=False)
        fill_traced_gaps(self.v0, self.src0, per, self.P.settings)      # the auto trace as stage C starts from it
        ps = self.info.get("panel_scale") or {}
        self.scale = dict(left=ps.get("left", self.info.get("left", 0.0)), right=ps.get("right", self.info.get("right", 1.0)),
                          type=ps.get("type", self.info.get("type", "linear")))
        self.panel = None
        p = panel_path(st, k)
        if self.use_panel and p.exists():
            from PIL import Image
            self.panel = np.asarray(Image.open(p).convert("L")) < 128
        self.width = float(self.panel.shape[1] if self.panel is not None else (self.info.get("panel_width") or self.info.get("width") or 100.0))
        fin = np.isfinite(self.d)
        self.top, self.base = float(self.d[fin].min()), float(self.d[fin].max())
        self.view = [self.top, min(self.base, self.top + self.window_ft)]
        self.sel = None; self.spot = -1

    def anchors(self):
        return self.store.list_anchors(self.name, depth_range=(self.top, self.base))

    def _get_packed_mask(self, name: str):
        from .panel_layers import load_packed_mask
        with self._lock:
            if name not in self._packed_masks:
                self._packed_masks[name] = load_packed_mask(self.store, name)
            return self._packed_masks[name]

    def current(self) -> np.ndarray:
        """The curve with every fix applied, as stage C writes it (kept until the next change)."""
        with self._lock:
            if self._cur is None:
                anchors = self.anchors()
                need = any(a.kind == "wrap" or (a.kind == "point" and a.settings.get("method", "retrace") != "drag") for a in anchors)
                clean = self._get_packed_mask(f"B/{self.key}/clean") if need else None
                self._clean = clean
                v = self.v0.copy()
                apply_fixes(
                    self.store, self.name, self.d, v, self.src0.copy(),
                    dict(self._ctx, clean=clean),
                    retrace_cache=self._retrace_cache,
                )
                self._cur = v
            return self._cur

    def _changed(self) -> None:
        self._cur = self._spots = None

    def spots(self) -> list[dict]:
        """Depth stretches worth a look on the curve as it is now (the QC flags: excursions, copies, jumps, spikes)."""
        if self._spots is None:
            from pylogdigitizer.las_export import resample
            from .curve_rules import family_of
            from .qc_rules import check_spots, qc_curve
            ok = np.isfinite(self.d)
            self._spots = []
            if ok.sum() >= 20:
                g, gv = resample(self.d[ok], self.current()[ok], 0.5)
                flags, _ = qc_curve(self.name, gv, gv, 0.5, self.info.get("family") or family_of(self.name))
                self._spots = check_spots(g, flags)
        return self._spots

    def reviewed_ids(self) -> set:
        return set(self.store.get_meta("nb_reviewed", []) or []) & {c["id"] for c in self.queue}

    def progress(self) -> str:
        n = len(self.reviewed_ids())
        return f"section {self.i + 1} / {len(self.queue)} · reviewed {n} / {len(self.queue)} ({round(100 * n / len(self.queue))}%)"

    # ------------------------------------------------------------------ actions (each one undoable in the .pld)
    def add_point(self, depth: float, value: float, **settings):
        s = {**self.next_settings, **settings}
        a = self.store.add_anchor(self.name, float(depth), float(value), scan_px=None, **s)
        self.sel = a.id; self._changed()
        return a

    def add_range(self, kind: str, d0: float, d1: float, side: str | None = None):
        s = dict(side=side or "right") if kind == "wrap" else {}
        a = self.store.add_anchor(self.name, float(d0), kind=kind, depth_end_ft=float(d1), **s)
        self.sel = a.id; self._changed()
        return a

    def set_selected(self, **settings):
        """Change the selected anchor's own settings (or the next anchor's, with nothing selected)."""
        if self.sel is None:
            self.next_settings.update(settings); return None
        a = self.store.update_anchor(self.sel, **settings); self._changed()
        return a

    def delete_selected(self) -> bool:
        if self.sel is None:
            return False
        ok = self.store.delete_anchor(self.sel); self.sel = None; self._changed()
        return ok

    def nearest(self, depth: float, value: float | None = None, tol_ft: float = 2.0):
        best, bd = None, tol_ft
        for a in self.anchors():
            dd = 0.0 if a.kind != "point" and a.depth_ft <= depth <= a.depth_end_ft else abs(a.depth_ft - depth)
            if dd <= bd:
                best, bd = a, dd
        return best

    def undo(self):
        self.sel = None; r = self.store.undo(); self._changed(); return r

    def redo(self):
        self.sel = None; r = self.store.redo(); self._changed(); return r

    def clear(self) -> int:
        """Remove every fix of this curve (one undo step)."""
        self.sel = None; n = self.store.delete_anchors([a.id for a in self.anchors()]); self._changed(); return n

    def revert_all(self) -> int:
        """Back to the automatic trace: remove every fix of every curve of this well (one undo step)."""
        names = {c["name"] for c in self.queue}
        self.sel = None
        n = self.store.delete_anchors([a.id for a in self.store.list_anchors() if a.curve in names]); self._changed(); return n

    def edit_count(self) -> int:
        names = {c["name"] for c in self.queue}
        return sum(a.curve in names for a in self.store.list_anchors())

    def signature(self) -> str:
        """Fingerprint of all fixes: it differs from the one stored at the last save when the LAS is out of date."""
        h = hashlib.sha1()
        for a in self.store.list_anchors():
            h.update(f"{a.id}:{a.modified}:{a.curve};".encode())
        return h.hexdigest()[:16]

    def las_is_current(self) -> bool:
        return (self.store.get_meta("nb_saved_sig") or hashlib.sha1().hexdigest()[:16]) == self.signature()

    def next_spot(self):
        sp = self.spots()
        if not sp:
            return None
        self.spot = (self.spot + 1) % len(sp); q = sp[self.spot]; m = (q["top"] + q["base"]) / 2
        self.view = [m - self.window_ft / 2, m + self.window_ft / 2]
        return q

    def mark_reviewed(self, done: bool = True) -> None:
        rv = set(self.store.get_meta("nb_reviewed", []) or [])
        rv.add(self.key) if done else rv.discard(self.key)
        self.store.put_meta("nb_reviewed", sorted(rv))

    # ------------------------------------------------------------------ the picture and the dots (browser editor)
    def start_depth(self) -> float:
        """Where the view opens: the start of the log body when it is known, else the first depth with a trace."""
        sd = self.info.get("start_depth")
        if sd is not None and self.top <= float(sd) <= self.base:
            return float(sd)
        ok = np.flatnonzero(np.isfinite(self.v0))
        return float(self.d[ok[0]]) if len(ok) else float(self.top)

    def can_retrace(self) -> bool:
        return bool(self._ctx.get("prow") is not None and self._ctx.get("scale") and self.store.has_array(f"B/{self.key}/clean"))

    def _row_map(self):
        """(depth, panel row) of the stored samples, sorted by depth; None when the trace has no panel rows."""
        pr = self._ctx.get("prow")
        if pr is None:
            return None
        ok = np.isfinite(self.d) & np.isfinite(pr)
        if ok.sum() < 2:
            return None
        d, r = self.d[ok], np.asarray(pr, float)[ok]
        o = np.argsort(d)
        return d[o], r[o]

    def px(self, value):
        """Value on the curve's scale -> panel column (pixels from the left edge of the track)."""
        return value_to_panel(self.scale, self.width, value)

    def val(self, x):
        return panel_to_value(self.scale, self.width, x)

    def pixels_per_ft(self) -> float:
        m = self._row_map()
        if m is None or m[0][-1] <= m[0][0]:
            return 10.0
        return float((m[1][-1] - m[1][0]) / (m[0][-1] - m[0][0]))

    def layers(self) -> dict:
        from .panel_layers import available
        return available(self.store, self.key, self.info)

    def layer_png(self, kind: str, top: float, bottom: float, w: int, h: int):
        """(png bytes, depth of its first row, depth of its last row) for the depth window, or None when that look is not stored."""
        from .panel_layers import render_layer
        m = self._row_map()
        if m is None:
            return None
        r = np.interp([top, bottom], m[0], m[1]); r0, r1 = float(min(r)), float(max(r))
        png = render_layer(self.store, self.key, self.info, kind, (r0, r1), w, h, mask_cache=self._packed_masks)
        if png is None:
            return None
        o = np.argsort(m[1]); d0, d1 = np.interp([np.floor(r0), np.ceil(r1)], m[1][o], m[0][o])
        return png, float(d0), float(d1)

    def dots(self) -> list[dict]:
        out = []
        for a in self.anchors():
            s = a.settings
            if a.kind == "point":
                out.append(dict(id=a.id, kind="point", depth=a.depth_ft, x=float(self.px(a.value)), value=a.value, method=s.get("method", "retrace"),
                                window=s.get("effect_ft"), spacing=s.get("spacing_ft")))
            else:
                out.append(dict(id=a.id, kind=a.kind, depth=a.depth_ft, depth_end=a.depth_end_ft, side=s.get("side")))
        return out

    def handles(self, top: float, bottom: float, spacing_ft: float = 1.0, limit: int = 400) -> list[list[float]]:
        """The data points to show as dots: the curve every spacing_ft, the rows that stick out between those (spikes), and the dots' rows."""
        d = self.d; n = len(d)
        i0 = max(0, int(np.searchsorted(d, top, "left")) - 1); i1 = min(n, int(np.searchsorted(d, bottom, "right")) + 1)
        x = np.asarray(self.px(self.current()[i0:i1]), float); dd = d[i0:i1]; idx = np.flatnonzero(np.isfinite(x))
        if len(idx) < 2:
            return []
        k = np.floor(dd[idx] / max(float(spacing_ft), 0.05))
        pick = idx[np.r_[True, np.diff(k) != 0]]
        if len(pick) > 2:
            dev = np.abs(x[idx] - np.interp(dd[idx], dd[pick], x[pick]))
            pick = np.union1d(pick, idx[dev > 4.0])
        for a in self.anchors():
            if a.kind == "point" and top <= a.depth_ft <= bottom:
                pick = np.union1d(pick, [int(np.argmin(np.abs(dd - a.depth_ft)))])
        if len(pick) > limit:
            pick = pick[:: int(np.ceil(len(pick) / limit))]
        return [[round(float(dd[i]), 3), round(float(x[i]), 2)] for i in pick]

    def text_spans(self, top: float, bottom: float) -> list[list[float]]:
        """The text boxes the first trace was joined across, in the window: [[depth top, depth bottom, x left, x right]] (track pixels)."""
        boxes = self.info.get("text_boxes"); m = self._row_map()
        if not boxes or m is None:
            return []
        o = np.argsort(m[1]); out = []
        for r0, r1, x0, x1, _ in boxes:
            a, b = (float(v) for v in np.interp([r0, r1 + 1], m[1][o], m[0][o]))
            if b >= top and a <= bottom:
                out.append([round(a, 3), round(b, 3), float(x0), float(x1)])
        return out

    def others(self, top: float, bottom: float, px: int = 600) -> list[dict]:
        """The other curves of this track (same section, track and panel width): their stored trace on this curve's pixel axis."""
        from pylogdigitizer.trace_editor_app.curve_view import series
        with self._lock:
            if self._others_cache is None:
                cached = []
                for c in self.queue:
                    i = c["info"]
                    if c["id"] == self.key or c["section"] != self.queue[self.i]["section"] or i.get("track") != self.info.get("track") or i.get("panel_width") != self.info.get("panel_width"):
                        continue
                    d, v, src, per, _ = load_traced_curve(self.store, c["id"], i, with_mask=False)
                    fill_traced_gaps(v, src, per, self.P.settings)
                    ps = i.get("panel_scale") or {}
                    sc = dict(left=ps.get("left", i.get("left", 0.0)), right=ps.get("right", i.get("right", 1.0)), type=ps.get("type", i.get("type", "linear")))
                    cached.append((c["name"], d, value_to_panel(sc, self.width, v)))
                self._others_cache = cached
            cached = self._others_cache
        return [dict(name=name, **series(d, x, top, bottom, px)) for name, d, x in cached]

    def snap_x(self, depth: float, x: float, radius: float = 10.0) -> float:
        """Move x to the nearest ink of the grid-removed track image on that depth row (within radius pixels), else keep it."""
        m = self._row_map()
        if m is None:
            return x
        r = int(round(float(np.interp(depth, m[0], m[1]))))
        pm = self._get_packed_mask(f"B/{self.key}/clean")
        band = pm.rows(r - 1, r + 2) if pm is not None else None
        if band is None or not band.size:
            return x
        cols = np.flatnonzero(band.any(0)); cols = cols[(cols >= max(3.0, x - radius)) & (cols <= min(self.width - 3.0, x + radius))]
        return float(cols[np.argmin(np.abs(cols - x))]) if len(cols) else x

    def add_dot(self, depth: float, x: float, method: str = "retrace", window: float = 1.0, spacing: float = 1.0, snap: bool = True):
        """A new dot at depth and panel column x. Re-trace needs the stored track image, else the dot drags the line. Returns (anchor, note)."""
        note = ""
        if method == "retrace" and not self.can_retrace():
            method, note = "drag", "No stored track image: the dot drags the line."
        if snap and method == "retrace":
            x = self.snap_x(depth, x)
        return self.add_point(depth, float(self.val(x)), effect_ft=float(window), method=method, spacing_ft=float(spacing)), note

    def move_dot(self, aid: int, depth: float, x: float, snap: bool = True):
        """Move one dot: a re-trace dot freely, a drag dot along its own depth row (like the notebook editor)."""
        a = next((q for q in self.anchors() if q.id == aid and q.kind == "point"), None)
        if a is None:
            raise KeyError(aid)
        if a.settings.get("method") == "drag":
            depth = a.depth_ft
        elif snap:
            x = self.snap_x(depth, x)
        self.store.update_anchor(aid, depth_ft=float(depth), value=float(self.val(x)))
        self.sel = aid; self._changed()

    def delete_dot(self, aid: int) -> bool:
        self.sel = aid
        return self.delete_selected()

    def next_unreviewed_curve(self):
        rv = self.reviewed_ids()
        for k in range(1, len(self.queue) + 1):
            j = (self.i + k) % len(self.queue)
            if self.queue[j]["id"] not in rv:
                return j
        return None

    def save_apply(self, report=None, las_dir=None) -> dict:
        """Rebuild C, D and QC with the fixes (only what changed is redone). report(stage, n, N, text) gets the progress;
        las_dir = the folder for the well LAS (default: next to the .pld)."""
        if las_dir is not None and self.P.settings.get("out_dir") != str(las_dir):
            self.P.update_settings(out_dir=str(las_dir))
        old = self.P.progress
        if report is not None:
            self.P.progress = Progress(report)
        try:
            res = self.P.run(["C", "D", "QC"])
        finally:
            self.P.progress = old
        if not any(r.get("failed") for r in res.values()):
            self.store.put_meta("nb_saved_sig", self.signature())
        return res

    def close(self):
        self._cur = self._spots = self._clean = self._others_cache = None
        self._retrace_cache.clear()
        self._packed_masks.clear()
        self.P.close()

    # ------------------------------------------------------------------ window
    def show(self, figsize=(12, 8)):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button, CheckButtons, RadioButtons, Slider
        self.fig = fig = plt.figure(figsize=figsize)
        self.ax = fig.add_axes([0.22, 0.08, 0.62, 0.86]); self.axs = fig.add_axes([0.86, 0.08, 0.06, 0.86])
        self.msg = fig.text(0.22, 0.965, "", fontsize=9)
        b = lambda y, label, fn, h=0.04: (lambda w: (w.on_clicked(lambda _e: fn()), w)[1])(Button(fig.add_axes([0.02, y, 0.17, h]), label))
        self.w = dict(
            undo=b(0.92, "Undo (z)", lambda: self._do(self.undo)), redo=b(0.875, "Redo (y)", lambda: self._do(self.redo)),
            clear=b(0.83, "Clear this section", lambda: self._do(self.clear)),
            save=b(0.77, "Save & apply (C, D, QC)", lambda: self._do(self.save_apply, "saved: LAS and QC rebuilt")),
            spot=b(0.725, "Next QC spot (n)", lambda: self._do(self.next_spot)),
            prev=b(0.66, "◀ previous section", lambda: self._do(lambda: self.load(self.i - 1))),
            nxt=b(0.615, "Reviewed — next ▶", lambda: self._do(lambda: (self.mark_reviewed(), self.load(self.i + 1)))))
        self.w["eff"] = Slider(fig.add_axes([0.06, 0.53, 0.12, 0.025]), "effect ft", 0.1, 50.0, valinit=self.next_settings["effect_ft"])
        self.w["sp"] = Slider(fig.add_axes([0.06, 0.49, 0.12, 0.025]), "spacing", 0.1, 10.0, valinit=self.next_settings["spacing_ft"])
        self.w["meth"] = RadioButtons(fig.add_axes([0.02, 0.37, 0.17, 0.09]), ["re-trace on ink", "drag the line"])
        self.w["mode"] = RadioButtons(fig.add_axes([0.02, 0.24, 0.17, 0.11]), ["anchor (a)", "void (v)", "wrap (w)"])
        self.w["lay"] = CheckButtons(fig.add_axes([0.02, 0.10, 0.17, 0.11]), ["track image", "old curve (dotted)", "fixes"], [True, True, True])
        self.w["eff"].on_changed(lambda v: self._setting(effect_ft=float(v)))
        self.w["sp"].on_changed(lambda v: self._setting(spacing_ft=float(v)))
        self.w["meth"].on_clicked(lambda lab: self._setting(method=METHODS[0 if lab.startswith("re") else 1]))
        self.w["mode"].on_clicked(lambda lab: setattr(self, "mode", lab.split()[0]) or self.draw())
        self.w["lay"].on_clicked(lambda _l: self.draw())
        fig.canvas.mpl_connect("button_press_event", self._click)
        fig.canvas.mpl_connect("scroll_event", self._scroll)
        fig.canvas.mpl_connect("key_press_event", self._key)
        self.draw()
        return fig

    def _do(self, fn, ok: str | None = None):
        try:
            r = fn(); self._note(ok or (f"{fn.__name__}: {r}" if isinstance(r, str) else ""))
        except Exception as e:
            self._note(f"{type(e).__name__}: {e}")
        self.draw()

    def _note(self, t: str):
        if self.fig is not None and t:
            self.msg.set_text(t)

    def _setting(self, **kw):
        if getattr(self, "_quiet", False):
            return
        self.set_selected(**kw); self.draw()

    def _click(self, ev):
        if ev.inaxes is self.axs and ev.ydata is not None:
            h = self.view[1] - self.view[0]; self.view = [ev.ydata - h / 2, ev.ydata + h / 2]; self.draw(); return
        if ev.inaxes is not self.ax or ev.xdata is None:
            return
        d, x = float(ev.ydata), float(ev.xdata)
        hit = self.nearest(d, tol_ft=0.012 * (self.view[1] - self.view[0]))
        if ev.button == 3:
            if hit is not None:
                self.sel = hit.id; self._do(self.delete_selected, "fix deleted")
            return
        if self.mode in ("void", "wrap"):
            if self.pending_range is None:
                self.pending_range = d; self._note(f"{self.mode}: now click the other end"); return
            d0 = self.pending_range; self.pending_range = None
            side = "right" if x > self.width / 2 else "left"
            self._do(lambda: self.add_range(self.mode, d0, d, side), f"{self.mode} {min(d0, d):.1f}-{max(d0, d):.1f} ft"); return
        if hit is not None:
            self.sel = hit.id; self._sync_widgets(hit); self.draw(); return
        self._do(lambda: self.add_point(d, float(panel_to_value(self.scale, self.width, x))), f"anchor at {d:.1f} ft")

    def _sync_widgets(self, a):
        self._quiet = True
        try:
            s = a.settings
            if "effect_ft" in s:
                self.w["eff"].set_val(float(s["effect_ft"]))
            if "spacing_ft" in s:
                self.w["sp"].set_val(float(s["spacing_ft"]))
            if "method" in s:
                self.w["meth"].set_active(METHODS.index(s["method"]))
        finally:
            self._quiet = False
        self._note(f"selected {a.kind} at {a.depth_ft:.1f} ft: sliders now change this fix only")

    def _scroll(self, ev):
        h = self.view[1] - self.view[0]; dy = (0.15 if ev.button == "down" else -0.15) * h
        self.view = [self.view[0] + dy, self.view[1] + dy]; self.draw()

    def _key(self, ev):
        k = (ev.key or "").lower()
        acts = dict(z=self.undo, y=self.redo, d=self.delete_selected, n=self.next_spot)
        if k in acts:
            self._do(acts[k])
        elif k in ("a", "v", "w"):
            self.mode = dict(a="anchor", v="void", w="wrap")[k]; self.w["mode"].set_active("avw".index(k)); self.draw()
        elif k == "escape":
            self.sel = None; self.pending_range = None; self.draw()

    def draw(self):
        if self.fig is None:
            return
        ax, axs = self.ax, self.axs; ax.clear(); axs.clear()
        img_on, ghost_on, fix_on = self.w["lay"].get_status()
        W = self.width; vx = lambda v: value_to_panel(self.scale, W, v)
        if img_on and self.panel is not None:
            ax.imshow(~self.panel, cmap="gray", aspect="auto", extent=[0, W, self.base, self.top], alpha=0.75, interpolation="nearest")
        cur = self.current(); xc = vx(cur); x0 = vx(self.v0)
        if ghost_on:
            ax.plot(x0, self.d, ":", color="0.25", lw=1.4, label="old curve")
        changed = np.isfinite(cur) & ~np.isclose(cur, self.v0, equal_nan=True)
        ax.plot(xc, self.d, "-", color="#d62728", lw=1.6, label="curve")         # NaN rows break the line
        ax.plot(np.where(changed, xc, np.nan), self.d, "-", color="#16a34a", lw=2.4, label="changed by a fix")
        if fix_on:
            for a in self.anchors():
                sel = a.id == self.sel
                if a.kind == "point":
                    ax.plot([vx(a.value)], [a.depth_ft], "o", ms=9 if sel else 7, mfc="#2563eb" if a.settings.get("method") == "drag" else "#16a34a",
                            mec="#f59e0b" if sel else "white", mew=2.5 if sel else 1.5, zorder=5)
                else:
                    ax.axhspan(a.depth_ft, a.depth_end_ft, color="#94a3b8" if a.kind == "void" else "#9333ea", alpha=0.3 if sel else 0.18)
        sp = self.spots()
        if 0 <= self.spot < len(sp):
            ax.axhspan(sp[self.spot]["top"], sp[self.spot]["base"], color="#facc15", alpha=0.25)
        ax.set_xlim(-0.1 * W, 1.1 * W); ax.set_ylim(self.view[1], self.view[0]); ax.set_ylabel("depth (ft)")
        ax.set_xticks([0, W]); ax.set_xticklabels([f"{self.scale['left']:g}", f"{self.scale['right']:g}"])
        ax.set_title(f"{self.name} · {self.key.split('/')[0]} · {self.progress()} · mode: {self.mode}", fontsize=10)
        ax.legend(loc="lower right", fontsize=8)
        axs.plot(xc, self.d, "-", color="#d62728", lw=0.7)
        for q in sp:
            axs.axhspan(q["top"], q["base"], color="#dc2626", alpha=0.3)
        axs.axhspan(self.view[0], self.view[1], color="#2563eb", alpha=0.15)
        axs.set_ylim(self.base, self.top); axs.set_xticks([]); axs.set_yticks([]); axs.set_title("jump", fontsize=8)
        self.fig.canvas.draw_idle()


def edit(pld, curve: str | None = None, **kw) -> TraceEditor:
    """Open the notebook editor on a well's .pld (in Jupyter: run %matplotlib widget first)."""
    ed = TraceEditor(pld, curve, **kw); ed.show()
    return ed


if __name__ == "__main__":                       # pragma: no cover
    import sys
    import matplotlib.pyplot as plt
    edit(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None); plt.show()
