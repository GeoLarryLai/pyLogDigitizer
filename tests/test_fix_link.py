# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Remembered fixes (fix_link) and the notebook editor: per-anchor settings, strokes as anchor chains,
wrap / void marks, round trip through the .pld, old hand corrections converted on open."""
import json

import numpy as np
import pytest

from pylogdigitizer.project import open_project
from pylogdigitizer.project.fix_link import (add_drag, apply_to_session, fix_settings, import_manual_json, panel_to_value,
                                             session_fixes, stroke_key, sync_store, value_to_panel)


class FakeDM:
    px_per_ft = 10.0
    def __call__(self, r):
        return 1000 + np.asarray(r, float) / 10
    def inverse(self, d):
        return (np.asarray(d, float) - 1000) * 10


class FakeSession:
    """The part of a tracing session that fix_link uses (rows = sheet rows, x = panel columns)."""
    def __init__(self):
        self.dm = FakeDM(); self.width = 200.0; self.scale = dict(left=0.0, right=150.0, type="linear")
        rows = np.arange(0, 3000, 2.0); self.T = dict(rows=rows, x=np.full(len(rows), 100.0), fy=2.0)
        self.anchors, self.anchor_window_ft, self.strokes, self.marks = [], {}, [], []
    def panel_to_sheet(self, r, x):
        return x + 10
    def sheet_to_panel(self, r, x):
        return x - 10
    def add_anchor(self, row, x, snap=True, window_ft=150.0, panel_x=False):
        a = (float(row), float(x)); self.anchors.append(a); self.anchor_window_ft[a] = float(window_ft); return a
    def add_stroke(self, pts, panel_x=False):
        self.strokes.append([(float(r), float(x)) for r, x in pts])
    def mark_rows(self, a, b, kind):
        self.marks.append([float(a), float(b), kind])


def keys(store, curve="GR"):
    return sorted((a.kind, round(a.depth_ft, 2), a.depth_end_ft and round(a.depth_end_ft, 2), a.settings.get("method"),
                   round(float(a.settings.get("effect_ft") or 0), 2), a.settings.get("side")) for a in store.list_anchors(curve))


def test_value_panel_round_trip():
    for sc in (dict(left=0, right=150, type="linear"), dict(left=0.2, right=2000, type="log")):
        v = panel_to_value(sc, 300, [0, 75, 300])
        assert np.allclose(value_to_panel(sc, 300, v), [0, 75, 300])


def test_session_fixes_round_trip_and_per_anchor_change(tmp_path):
    s = FakeSession()
    a = s.add_anchor(500, 120, window_ft=3.0)
    add_drag(s, 800, 60, 2.0)                                                   # a drag anchor (short stroke)
    s.add_stroke([(1000, 100), (1100, 110), (1200, 120)]); fix_settings(s)[stroke_key(s.strokes[-1])] = dict(method="drag", spacing_ft=2.0)
    s.marks = [[1500, 1600, "wrapped_left"], [2000, 2100, "no_curve"]]
    with open_project(tmp_path / "W.pld") as st:
        r = sync_store(st, "GR", session_fixes(s))
        an = st.list_anchors("GR")
        assert r["added"] == len(an) == 1 + 1 + 11 + 2                            # stroke 1100-1120 ft every 2 ft = 11 anchors
        drag = [x for x in an if x.settings.get("method") == "drag" and not x.settings.get("chain")][0]
        assert drag.depth_ft == pytest.approx(1080) and drag.value == pytest.approx(45) and drag.settings["effect_ft"] == 2.0
        wrap = st.list_anchors("GR", kind="wrap")[0]; assert wrap.settings["side"] == "left" and wrap.depth_end_ft == pytest.approx(1160)
        assert sync_store(st, "GR", session_fixes(s)) == dict(added=0, deleted=0)   # nothing changed: nothing written
        # change ONE anchor's effect range: only that anchor is replaced, every other keeps its id and settings
        ids = {x.id for x in an}
        s.anchor_window_ft[a] = 5.0
        assert sync_store(st, "GR", session_fixes(s)) == dict(added=1, deleted=1)
        an2 = st.list_anchors("GR"); assert len(ids & {x.id for x in an2}) == len(an) - 1
        assert [x.settings["effect_ft"] for x in an2 if x.kind == "point" and x.settings.get("method") == "retrace"] == [5.0]
        # a fresh session gets the same fixes back from the store
        s2 = FakeSession(); n = apply_to_session(s2, st.list_anchors("GR"))
        assert n == len(an2) and len(s2.anchors) == 1 and len(s2.strokes) == 2 and len(s2.marks) == 2
        assert sync_store(st, "GR", session_fixes(s2)) == dict(added=0, deleted=0)
        st.undo(); assert [x.settings["effect_ft"] for x in st.list_anchors("GR", kind="point") if x.settings.get("method") == "retrace"] == [3.0]


def test_old_manual_json_converted_once(tmp_path):
    d = tmp_path / "out"; d.mkdir()
    rows = np.arange(0, 2000, 1.0)
    np.savez(d / "W_s1.trace.npz", r0=rows, d0=1000 + rows / 10, fit0=np.array([200 / 150, 0.0]))
    (d / "W_s1.trace.json").write_text(json.dumps([dict(name="GR", type="linear", left=0, right=150)]), encoding="utf-8")
    (d / "W_s1.GR.manual.json").write_text(json.dumps(dict(curve="GR", version=1, dots=[
        dict(row=500, x=100, window_ft=2.0, spacing_ft=1.0, method=1), dict(row=900, x=50, window_ft=4.0, spacing_ft=0.5, method=0)])), encoding="utf-8")
    (d / "W_s1.SP.manual.json").write_text(json.dumps(dict(curve="SP", dots=[])), encoding="utf-8")
    with open_project(tmp_path / "W.pld") as st:
        r = import_manual_json(st, d)
        assert r["files"] == 1 and r["anchors"] == 2 and any("SP" in x for x in r["skipped"])
        a, b = st.list_anchors("GR")
        assert a.depth_ft == pytest.approx(1050) and a.value == pytest.approx(75) and a.settings["method"] == "drag" and a.settings["effect_ft"] == 2.0
        assert b.settings["method"] == "retrace" and b.settings["spacing_ft"] == 0.5
        assert import_manual_json(st, d)["files"] == 0                              # already converted


def test_notebook_editor_shares_the_store(tmp_path):
    pytest.importorskip("matplotlib"); import matplotlib; matplotlib.use("Agg")
    from pylogdigitizer.project.notebook_editor import TraceEditor
    p = tmp_path / "W.pld"
    with open_project(p, well="W") as st:
        st.put_section("s1", "scan.tif", 0, 1000)
        st.put_curve("s1", "GR", left=0.0, right=150.0, type="linear", width=300)
        d = 1000 + np.arange(0, 200, 0.5); v = 60 + 10 * np.sin(d / 7)
        st.put_array("B/s1/GR/depth", d); st.put_array("B/s1/GR/value", v); st.put_array("B/s1/GR/source", np.zeros(len(d)))
    ed = TraceEditor(p)
    try:
        a = ed.add_point(1050, 120, method="drag", effect_ft=5.0)
        b = ed.add_point(1150, 30, method="drag", effect_ft=5.0)
        cur = ed.current(); k = int(np.argmin(abs(ed.d - 1050)))
        assert cur[k] == pytest.approx(120) and abs(cur[int(np.argmin(abs(ed.d - 1080)))] - ed.v0[int(np.argmin(abs(ed.d - 1080)))]) < 1e-9
        ed.sel = a.id; ed.set_selected(effect_ft=2.0)                               # this anchor only
        assert ed.store.get_anchor(a.id).settings["effect_ft"] == 2.0 and ed.store.get_anchor(b.id).settings["effect_ft"] == 5.0
        ed.undo(); assert ed.store.get_anchor(a.id).settings["effect_ft"] == 5.0
        ed.redo(); assert ed.store.get_anchor(a.id).settings["effect_ft"] == 2.0
        ed.add_range("void", 1170, 1180); assert np.isnan(ed.current()[int(np.argmin(abs(ed.d - 1175)))])
        ed.sel = b.id; assert ed.delete_selected() and len(ed.anchors()) == 2
        assert ed.nearest(1050.5).id == a.id
        fig = ed.show(); ed.draw(); assert fig is not None
        ed.mark_reviewed(); assert "reviewed 1 / 1 (100%)" in ed.progress()
    finally:
        ed.close()
