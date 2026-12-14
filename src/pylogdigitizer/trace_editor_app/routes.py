# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""routes: the HTTP API of the curve editor. One well is open at a time; opening another one frees the first.

All work on the open project runs on one worker thread (the project file is a SQLite connection). The page gets
decimated curves for the window it shows; edits, review marks and undo go straight into the .pld."""
from __future__ import annotations

import gc
import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from fastapi import Body, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from pylogdigitizer.project.notebook_editor import TraceEditor
from pylogdigitizer.project.store import ProjectError

from . import curve_view
from .well_index import WellIndex

LAS_FOLDER = "edited_las"
MAX_EDITS_LISTED = 300
TOOLS = ("dot", "move", "remove", "anchor", "drag", "void", "wrap", "delete")


class _Open:
    """The one open well."""
    def __init__(self, wid: str, ed: TraceEditor):
        self.wid, self.ed = wid, ed


def install(app, root: Path, runner) -> None:
    index = WellIndex(root)
    one = ThreadPoolExecutor(max_workers=1, thread_name_prefix="editor")      # every project call runs here
    box: dict[str, _Open | None] = dict(open=None)

    def run(fn):
        return one.submit(fn).result()

    @app.middleware("http")
    async def same_origin_writes(request: Request, call_next):
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            if origin is not None and urlsplit(origin).netloc != request.headers.get("host"):
                return JSONResponse({"detail": "cross-origin request refused"}, status_code=403)
        return await call_next(request)

    def need() -> _Open:
        o = box["open"]
        if o is None:
            raise HTTPException(400, "open a well first")
        return o

    def close_open() -> None:
        o = box["open"]
        if o is not None:
            box["open"] = None
            try:
                o.ed.close()
            finally:
                index.forget(o.wid)
        gc.collect()                                  # the curve and its track image are released before the next well

    def can_retrace(ed: TraceEditor) -> bool:
        return bool(ed._ctx.get("prow") is not None and ed._ctx.get("scale") and ed.store.has_array(f"B/{ed.key}/clean"))

    def anchor_row(a) -> dict:
        return dict(id=a.id, kind=a.kind, depth=a.depth_ft, depth_end=a.depth_end_ft, value=a.value,
                    method=a.settings.get("method"), effect_ft=a.settings.get("effect_ft"), side=a.settings.get("side"))

    def state(o: _Open) -> dict:
        ed = o.ed; st = ed.store
        counts = Counter(a.curve for a in st.list_anchors())
        rv = ed.reviewed_ids(); N = len(ed.queue)
        mine = ed.anchors()
        return dict(
            well=dict(id=o.wid, name=st.well), current=ed.i, n_curves=N,
            curves=[dict(i=i, name=c["name"], section=c["section"], unit=c["info"].get("unit") or "", reviewed=c["id"] in rv,
                         edits=counts.get(c["name"], 0)) for i, c in enumerate(ed.queue)],
            reviewed=len(rv), pct=round(100 * len(rv) / N) if N else 0, is_reviewed=ed.key in rv,
            can_undo=st.can_undo(), can_redo=st.can_redo(), edits_total=ed.edit_count(), edits=[anchor_row(a) for a in mine[:MAX_EDITS_LISTED]],
            n_edits=len(mine), las_current=ed.las_is_current(), can_retrace=can_retrace(ed),
            width=ed.width, ppf=ed.pixels_per_ft(), start=ed.start_depth(), layers=ed.layers(), dots=ed.dots(), name=ed.name,
            scale=ed.scale, range=[ed.top, ed.base], spots=ed.spots(), unit=ed.info.get("unit") or "",
            has_fixes_in_trace=bool(ed.info.get("has_fixes")))

    @app.get("/editor/api/wells")
    def wells():
        rows = run(index.listing)
        return dict(folder=root.name, wells=rows, n=len(rows))

    @app.post("/editor/api/open")
    def open_well(body: dict = Body(...)):
        wid = str(body.get("id", ""))

        def work():
            try:
                path = index.path_of(wid)
            except KeyError:
                raise HTTPException(404, "that project is no longer in the folder")
            close_open()
            try:
                ed = TraceEditor(path, panel=False)
            except ValueError:
                raise HTTPException(400, "This project has no stored traces yet. Trace the scan in the app and export once, or run the batch command.")
            except ProjectError as ex:
                raise HTTPException(400, str(ex))
            box["open"] = o = _Open(wid, ed)
            return state(o)
        return run(work)

    @app.post("/editor/api/curve")
    def pick_curve(body: dict = Body(...)):
        def work():
            o = need(); i = int(body.get("index", 0))
            if not 0 <= i < len(o.ed.queue):
                raise HTTPException(400, "no such curve")
            o.ed.load(i)
            return state(o)
        return run(work)

    @app.get("/editor/api/state")
    def get_state():
        return run(lambda: state(need()))

    @app.get("/editor/api/view")
    def view(top: float, bottom: float, px: int = 800, spacing: float = 1.0):
        def work():
            ed = need().ed
            if not (math.isfinite(top) and math.isfinite(bottom) and bottom > top):
                raise HTTPException(400, "bad depth window")
            n = max(200, min(int(px) * 3, 6000))
            cur = ed.current(); changed = np.isfinite(cur) & ~np.isclose(cur, ed.v0, equal_nan=True)
            X = lambda v: np.asarray(ed.px(v), float)                # the page draws in track pixels
            return dict(top=top, bottom=bottom,
                        auto=curve_view.series(ed.d, X(ed.v0), top, bottom, n),
                        cur=curve_view.series(ed.d, X(cur), top, bottom, n),
                        edited=curve_view.series(ed.d, np.where(changed, X(cur), np.nan), top, bottom, n),
                        handles=ed.handles(top, bottom, max(0.05, float(spacing))), others=ed.others(top, bottom, n),
                        text=ed.text_spans(top, bottom))
        return run(work)

    @app.get("/editor/api/overview")
    def overview(px: int = 600):
        def work():
            ed = need().ed
            ok = np.isfinite(ed.d)
            return dict(cur=curve_view.series(ed.d[ok], np.asarray(ed.px(ed.current()[ok]), float), ed.top, ed.base, max(200, min(int(px) * 3, 6000))))
        return run(work)

    @app.get("/editor/api/layer")
    def layer(kind: str, top: float, bottom: float, w: int = 600, h: int = 600):
        def work():
            ed = need().ed
            if not (math.isfinite(top) and math.isfinite(bottom) and bottom > top):
                raise HTTPException(400, "bad depth window")
            try:
                return ed.layer_png(kind, top, bottom, int(w), int(h))
            except ValueError:
                raise HTTPException(400, "unknown layer")
        r = run(work)
        if r is None:
            raise HTTPException(404, "this look is not stored for this curve")
        return Response(r[0], media_type="image/png", headers={"X-Top": repr(r[1]), "X-Bottom": repr(r[2]), "Cache-Control": "no-store"})

    @app.post("/editor/api/edit")
    def edit(body: dict = Body(...)):
        tool = str(body.get("tool"))
        if tool not in TOOLS:
            raise HTTPException(400, "unknown tool")

        def num(k, default=None):
            try:
                v = float(body.get(k, default))
            except (TypeError, ValueError):
                raise HTTPException(400, f"{k} must be a number")
            if not math.isfinite(v):
                raise HTTPException(400, f"{k} must be a number")
            return v

        def work():
            o = need(); ed = o.ed; note = ""
            depth = num("depth", 0.0) if tool == "remove" else num("depth")
            if tool == "dot":
                _, note = ed.add_dot(depth, num("x"), "drag" if body.get("method") == "drag" else "retrace", max(0.1, num("window", 1.0)),
                                     max(0.1, num("spacing", 1.0)), bool(body.get("snap", True)))
            elif tool == "move":
                try:
                    ed.move_dot(int(num("id")), depth, num("x"), bool(body.get("snap", True)))
                except KeyError:
                    raise HTTPException(400, "that dot is gone")
            elif tool == "remove":
                if not ed.delete_dot(int(num("id"))):
                    raise HTTPException(400, "that dot is gone")
            elif tool in ("anchor", "drag"):
                effect = num("effect_ft", 1.0)
                if effect <= 0:
                    raise HTTPException(400, "the effect range must be more than 0 ft")
                method = "drag" if tool == "drag" else "retrace"
                if method == "retrace" and not can_retrace(ed):
                    method = "drag"; note = "This curve has no stored track image, so the point pulls the line (drag) instead of re-tracing."
                ed.add_point(depth, num("value"), effect_ft=effect, method=method)
            elif tool in ("void", "wrap"):
                d1 = num("depth_end")
                if tool == "wrap" and not can_retrace(ed):
                    raise HTTPException(400, "A wrap mark needs the track image, which this curve does not have stored.")
                if d1 == depth:
                    raise HTTPException(400, "pick two different depths")
                ed.add_range(tool, depth, d1, "left" if body.get("side") == "left" else "right")
            else:
                hit = ed.nearest(depth, tol_ft=max(num("tol_ft", 1.0), 0.05))
                if hit is None:
                    raise HTTPException(400, "no edit there: click on an edit marker or band")
                ed.sel = hit.id; ed.delete_selected()
            return dict(state(o), note=note)
        return run(work)

    def history(fn_name: str):
        def work():
            o = need(); done = getattr(o.ed, fn_name)()
            if done is None:
                raise HTTPException(400, "nothing to " + fn_name)
            return dict(state(o), done=done)
        return run(work)

    @app.post("/editor/api/undo")
    def undo():
        return history("undo")

    @app.post("/editor/api/redo")
    def redo():
        return history("redo")

    @app.post("/editor/api/clear")
    def clear():
        def work():
            o = need(); n = o.ed.clear()
            return dict(state(o), done=n)
        return run(work)

    @app.post("/editor/api/revert")
    def revert():
        def work():
            o = need(); n = o.ed.revert_all()
            return dict(state(o), done=n)
        return run(work)

    @app.post("/editor/api/review")
    def review(body: dict = Body(...)):
        def work():
            o = need(); o.ed.mark_reviewed(bool(body.get("done", True)))
            return state(o)
        return run(work)

    @app.post("/editor/api/save")
    def save():
        def work_job(job):
            def inner():
                o = need(); ed = o.ed
                las_dir = root / LAS_FOLDER / index.files[o.wid].parent.relative_to(root)
                nC = len(ed.queue); N = nC + 2; offset = dict(C=0, D=nC, QC=nC + 1)

                def report(stage, n, total, text=""):
                    job.progress(offset.get(stage, 0) + (n if total else 1), N, f"{text}".strip())
                job.progress(0, N, "starting")
                res = ed.save_apply(report, las_dir)
                failed = sum(r.get("failed", 0) for r in res.values())
                las = las_dir / f"{ed.store.well}.las"
                index.forget(o.wid)
                return dict(las=las.relative_to(root).as_posix() if las.exists() else None, failed=failed, state=state(o))
            return run(inner)
        j = runner.submit("Update LAS", work_job)
        return dict(job=j.as_dict())

    @app.post("/editor/api/refresh")
    def refresh():
        return wells()

    def stop() -> None:
        """Close the open project (the launcher calls this when the server has stopped)."""
        try:
            run(close_open)
        finally:
            one.shutdown(wait=False)
    app.state.close_editor = stop
