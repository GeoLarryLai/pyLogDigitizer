# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""App traces in the well's .pld: the traced curves of the app, stored the same way as the pipeline's stage B.

B/<section>/<curve>/depth, value, source hold the trace as the tracer made it (before any hand fix), plus
x / prow / clean (the line's panel column, panel row and the track image mask) so the editor can re-trace
anchors the same way stage C does. The hand fixes themselves stay anchors (fix_link), so a stored trace plus the
anchors always gives the edited curve and the stored trace is the automatic one that "revert" goes back to.
"""
from __future__ import annotations

import numpy as np

from .pipeline import SOURCE_TRACED, put_mask
from .store import ProjectStore

APP_STAGE_NOTE = "traced in the app"


def trace_arrays(s) -> dict | None:
    """The traced curve of a tracing session as arrays (None while it has no trace or no depth scale yet)."""
    if getattr(s, "T", None) is None or getattr(s, "dm", None) is None or s.scale is None:
        return None
    from pylogdigitizer.workflows import color_curve_values
    d, v = color_curve_values(s)
    d, v = np.asarray(d, float), np.asarray(v, float)
    T = s.T
    out = dict(depth=d, value=v, source=np.where(np.isfinite(v), SOURCE_TRACED, np.nan))
    rows = np.asarray(T["rows"], float)
    if len(rows) == len(d) and T.get("x") is not None:
        out["x"] = np.asarray(T["x"], float)
        out["prow"] = rows - float(s.section["rows"][0])
    clean = T.get("traced_panel") if T.get("traced_panel") is not None else s.pan
    if clean is not None and "x" in out:
        out["clean"] = np.asarray(clean).astype(bool)
    if s.pan is not None and "x" in out:
        from .pipeline import panel_geometry
        out["panel"] = np.asarray(s.pan); out["geo"] = panel_geometry(s)
    return out


def has_stored_trace(store: ProjectStore, section: str, name: str) -> bool:
    return store.has_array(f"B/{section}/{name}/depth")


def save_session_trace(store: ProjectStore, section: str, name: str, s, unit: str | None = None, track: str | None = None,
                       overwrite: bool = True, has_fixes: bool = False, link: dict | None = None, start_depth: float | None = None) -> bool:
    """Store the session's trace of one curve in the project (True = written). overwrite=False keeps a trace that is
    already stored. has_fixes marks a trace that already carries hand fixes (the editor then cannot go back to the plain auto trace)."""
    if not overwrite and has_stored_trace(store, section, name):
        return False
    a = trace_arrays(s)
    if a is None or not len(a["depth"]):
        return False
    key = f"{section}/{name}"
    sc = s.scale
    with store.batch():
        store.delete_arrays(f"B/{key}/")
        for k in ("depth", "value", "source", "x", "prow"):
            if k in a:
                store.put_array(f"B/{key}/{k}", a[k])
        if "clean" in a:
            put_mask(store, f"B/{key}/clean", a["clean"])
        if a.get("panel") is not None:
            from .panel_layers import save_panel_images
            save_panel_images(store, key, a["panel"], a.get("geo"))
        orig = None
        if link and a.get("geo"):
            from .panel_layers import save_original_link
            orig = save_original_link(store, key, link)
        ok = np.isfinite(a["value"]); d = a["depth"][np.isfinite(a["depth"])]
        info = dict(unit=unit or "", track=track, left=float(sc["left"]), right=float(sc["right"]), type=sc.get("type", "linear"),
                    panel_scale=dict(left=float(sc["left"]), right=float(sc["right"]), type=sc.get("type", "linear"),
                                     backup=sc.get("backup"), wrap_side=sc.get("wrap_side")),
                    n=int(len(a["depth"])), traced=int(ok.sum()), app=True, has_fixes=bool(has_fixes),
                    depth_top=float(d.min()) if len(d) else None, depth_bottom=float(d.max()) if len(d) else None, notes=[])
        if "clean" in a:
            info["panel_width"] = int(a["clean"].shape[1])
        if getattr(s, "text_boxes", None) and "x" in a:
            from .pipeline import text_boxes_info
            info["text_boxes"] = text_boxes_info(s.text_boxes)
        if a.get("geo"):
            info["panel_geo"] = {k: a["geo"][k] for k in ("kind", "row0", "step", "width")}
        if orig:
            info["orig"] = orig
        if start_depth is not None and np.isfinite(start_depth):
            info["start_depth"] = float(start_depth)
        store.put_curve(section, name, **info)
        store.set_stage("B", key, "done", source="app", samples=int(ok.sum()), note=APP_STAGE_NOTE)
    return True
