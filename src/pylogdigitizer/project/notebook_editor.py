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
Save & apply runs stages C, D and QC so the LAS and QC include the fixes. Drag anchors and voids are
applied there now; re-trace anchors and wrap marks wait for the anchored re-trace of the tracer upgrade.
"""
from __future__ import annotations

import numpy as np

from .fix_link import panel_to_value, value_to_panel
from .pipeline import Project, apply_fixes, panel_path
from .store import DEFAULT_SETTINGS

METHODS = ("retrace", "drag")


class TraceEditor:
    """Editor state and actions (usable without a window: tests call the methods directly)."""

    def __init__(self, pld, curve: str | None = None, window_ft: float = 120.0):
        self.P = Project(pld); st = self.P.store
        self.queue = [c for c in st.list_curves() if st.has_array(f"B/{c['id']}/depth") and (curve is None or c["name"] == curve)]
        if not self.queue:
            self.P.close()
            raise ValueError("no traced curves in this project: run the stages up to B first")
        self.next_settings = dict(DEFAULT_SETTINGS); self.sel: int | None = None; self.mode = "anchor"
        self.window_ft = float(window_ft); self.pending_range: float | None = None; self.spot = -1
        self.fig = None; self.i = 0
        self.load(0)

    # ------------------------------------------------------------------ data
    @property
    def store(self):
        return self.P.store

    def load(self, i: int) -> None:
        self.i = int(i) % len(self.queue); c = self.queue[self.i]; st = self.store; k = c["id"]
        self.key, self.name, self.info = k, c["name"], c["info"]
        d = st.get_array(f"B/{k}/depth"); o = np.argsort(d)
        self.d = d[o]; self.v0 = st.get_array(f"B/{k}/value")[o]; self.src0 = st.get_array(f"B/{k}/source")[o]
        self.scale = dict(left=self.info.get("left", 0.0), right=self.info.get("right", 1.0), type=self.info.get("type", "linear"))
        self.panel = None
        p = panel_path(st, k)
        if p.exists():
            from PIL import Image
            self.panel = np.asarray(Image.open(p).convert("L")) < 128
        self.width = float(self.panel.shape[1] if self.panel is not None else (self.info.get("width") or 100.0))
        fin = np.isfinite(self.d)
        self.top, self.base = float(self.d[fin].min()), float(self.d[fin].max())
        self.view = [self.top, min(self.base, self.top + self.window_ft)]
        self.sel = None; self.spot = -1

    def anchors(self):
        return self.store.list_anchors(self.name, depth_range=(self.top, self.base))

    def current(self) -> np.ndarray:
        """The curve with the fixes that can be applied now (drag anchors, voids)."""
        v = self.v0.copy(); apply_fixes(self.store, self.name, self.d, v, self.src0.copy())
        return v

    def spots(self) -> list[dict]:
        sp = (self.store.get_meta("qc", {}) or {}).get(self.name, {}).get("spots", [])
        return [q for q in sp if q["base"] >= self.top and q["top"] <= self.base]

    def progress(self) -> str:
        done = set(self.store.get_meta("nb_reviewed", []) or []); n = sum(c["id"] in done for c in self.queue)
        return f"section {self.i + 1} / {len(self.queue)} · reviewed {n} / {len(self.queue)} ({round(100 * n / len(self.queue))}%)"

    # ------------------------------------------------------------------ actions (each one undoable in the .pld)
    def add_point(self, depth: float, value: float, **settings):
        s = {**self.next_settings, **settings}
        a = self.store.add_anchor(self.name, float(depth), float(value), scan_px=None, **s)
        self.sel = a.id
        return a

    def add_range(self, kind: str, d0: float, d1: float, side: str | None = None):
        s = dict(side=side or "right") if kind == "wrap" else {}
        a = self.store.add_anchor(self.name, float(d0), kind=kind, depth_end_ft=float(d1), **s)
        self.sel = a.id
        return a

    def set_selected(self, **settings):
        """Change the selected anchor's own settings (or the next anchor's, with nothing selected)."""
        if self.sel is None:
            self.next_settings.update(settings); return None
        return self.store.update_anchor(self.sel, **settings)

    def delete_selected(self) -> bool:
        if self.sel is None:
            return False
        ok = self.store.delete_anchor(self.sel); self.sel = None
        return ok

    def nearest(self, depth: float, value: float | None = None, tol_ft: float = 2.0):
        best, bd = None, tol_ft
        for a in self.anchors():
            dd = 0.0 if a.kind != "point" and a.depth_ft <= depth <= a.depth_end_ft else abs(a.depth_ft - depth)
            if dd <= bd:
                best, bd = a, dd
        return best

    def undo(self):
        self.sel = None; return self.store.undo()

    def redo(self):
        self.sel = None; return self.store.redo()

    def clear(self) -> int:
        self.sel = None; return self.store.delete_anchors([a.id for a in self.anchors()])

    def next_spot(self):
        sp = self.spots()
        if not sp:
            return None
        self.spot = (self.spot + 1) % len(sp); q = sp[self.spot]; m = (q["top"] + q["base"]) / 2
        self.view = [m - self.window_ft / 2, m + self.window_ft / 2]
        return q

    def mark_reviewed(self) -> None:
        done = set(self.store.get_meta("nb_reviewed", []) or []); done.add(self.key)
        self.store.put_meta("nb_reviewed", sorted(done))

    def save_apply(self) -> dict:
        """Rebuild C, D and QC with the fixes (only what changed is redone)."""
        return self.P.run(["C", "D", "QC"])

    def close(self):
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
