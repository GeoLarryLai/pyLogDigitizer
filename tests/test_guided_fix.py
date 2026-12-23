# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Guided fixing (pins as hard constraints, move/remove/undo, guide strokes, check spots, progress,
session + training data round trip, zero-pick equivalence). Synthetic two-curve scan, fast."""
import json
import numpy as np
import pytest

H, W = 3000, 320
xa = lambda r: 90 + 45 * np.sin(np.asarray(r) / 150)          # the wanted curve
xb = lambda r: 235 + 40 * np.cos(np.asarray(r) / 170)         # distractor


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    import cv2
    from PIL import Image
    from pylogdigitizer.las_export import write_las
    root = tmp_path_factory.mktemp("guided")
    d = root / "example_data" / "SYN_1"; d.mkdir(parents=True)
    img = np.full((H, W), 255, np.uint8); r = np.arange(H)
    cv2.polylines(img, [np.c_[xa(r), r].astype(np.int32).reshape(-1, 1, 2)], False, 0, 6)
    cv2.polylines(img, [np.c_[xb(r), r].astype(np.int32).reshape(-1, 1, 2)], False, 0, 4)
    Image.fromarray(img).save(d / "syn.tif")
    depth = 1000 + np.arange(0, 300, 0.5)
    write_las(d / "syn.las", depth, {"GR": xa((depth - 1000) * 10) / W * 150}, units={"GR": "API"})
    return root


def _session(project):
    from pylogdigitizer.assisted_tracing import AssistedSession
    s = AssistedSession(project / "example_data/SYN_1/syn.tif", curve="GR", well="SYN_1",
                        las_path=project / "example_data/SYN_1/syn.las", auto_layout=False, scale=(0, 150),
                        trace_kw={"straight_len": 0}).open()
    s.set_depth_anchors([(0, 1000), (H, 1300)]); s.set_section(box=(0, W), rows=(0, H)); s.auto_trace()
    return s


def _wrong_row(s):
    """A row where the automatic trace is on the distractor."""
    R = s.result(); bad = np.flatnonzero(np.abs(R["x_panel"] - xa(R["rows"])) > 40)
    assert len(bad), "synthetic trace should be partly wrong"
    return float(R["rows"][bad[len(bad) // 2]])


def test_zero_picks_equal_plain_trace(project):
    s0 = _session(project); s1 = _session(project)
    assert np.array_equal(s0.values, s1.values, equal_nan=True)
    v, x = s1.values.copy(), s1.T["x"].copy()
    s1.pin(_wrong_row(s1), float(xa(_wrong_row(s1))))
    s1.add_stroke([(500, float(xa(500))), (700, float(xa(700)))])
    assert not np.array_equal(s1.T["x"], x)
    assert s1.undo() == "stroke" and s1.undo() == "pin" and s1.undo() is None
    assert np.array_equal(s1.T["x"], x) and np.array_equal(s1.values, v, equal_nan=True)
    assert s1.anchors == [] and s1.strokes == [] and np.array_equal(s1.T["cost"], s1.T["cost0"])
    s1.auto_trace(anchors_panel=None, excluded=None, strokes=None)
    assert np.array_equal(s1.values, s0.values, equal_nan=True)


def test_pin_is_hard_constraint_move_remove(project):
    s = _session(project); r = _wrong_row(s)
    a = s.pin(r, float(xa(r)) + 3)                              # imprecise click, snapped to the ink
    k = int(np.argmin(np.abs(s.T["rows"] - a[0])))
    assert abs(s.T["x"][k] - a[1]) <= 1.5 * s.T["fx"]           # trace passes through the pin
    assert abs(a[1] - xa(r)) < 6
    e = s.progress()["last"]; assert e["action"] == "pin" and e["changed_ft"] > 0
    r2 = r + 150
    b = s.move_pin(0, r2, float(xa(r2)))
    assert len(s.anchors) == 1 and abs(s.anchors[0][0] - r2) < 1
    k = int(np.argmin(np.abs(s.T["rows"] - b[0]))); assert abs(s.T["x"][k] - b[1]) <= 1.5 * s.T["fx"]
    s.unpin(0); assert s.anchors == []
    assert s.undo() == "unpin" and len(s.anchors) == 1 and s.undo() == "move" and abs(s.anchors[0][0] - a[0]) < 1
    with pytest.raises(Exception):
        s.unpin(5)
    assert len(s.anchors) == 1                                  # a failed edit changes nothing


def test_guide_stroke_pulls_trace(project):
    s = _session(project); r = _wrong_row(s)
    pts = [(rr, float(xa(rr))) for rr in np.linspace(r - 60, r + 60, 7)]
    s.add_stroke(pts)
    R = s.result(); m = (R["rows"] >= r - 50) & (R["rows"] <= r + 50)
    assert np.abs(R["x_panel"][m] - xa(R["rows"][m])).max() < 10
    st = s.overlay()["strokes"][0]                              # stored one value per DP row (0.5.0)
    assert len(st) == len({s._dp(r) for r, _ in st}) and all(b[0] > a[0] for a, b in zip(st, st[1:]))
    s.remove_stroke(0); assert s.strokes == []


def test_check_spots_and_answers(project):
    s = _session(project); sp = s.check_spots()
    assert sp and all(c["x_panel"] is not None for p in sp for c in p["choices"])
    cross = [p for p in sp if p["kind"] == "crossover"]
    assert cross and cross[0]["question"] == "Does the curve go left or right here?"
    p = cross[0]; want = min(p["choices"], key=lambda c: abs(c["x_panel"] - xa(p["row"])))
    s.answer_spot(p["id"], want["id"])
    assert s.decisions[-1]["choice"] == want["id"] and len(s.anchors) == 1
    assert all(not (q["k0"] <= p["k"] <= q["k1"]) for q in s.check_spots())      # not asked again
    left = s.check_spots()
    if left:
        s.answer_spot(left[0]["id"], "skip"); assert s.decisions[-1]["choice"] == "skip"
    assert np.asarray(s.disagreement).shape == s.T["x"].shape


def test_progress_settles(project):
    s = _session(project); assert s.progress()["last"] is None
    r = _wrong_row(s); s.pin(r, float(xa(r)))
    k = int(np.argmin(np.abs(s.T["rows"] - (r + 30))))
    s.pin(float(s.T["rows"][k]), float(s.T["x"][k]), panel_x=True)          # clicks on the trace itself:
    k = int(np.argmin(np.abs(s.T["rows"] - (r - 30))))
    s.pin(float(s.T["rows"][k]), float(s.T["x"][k]), panel_x=True)          # nothing changes
    k = int(np.argmin(np.abs(s.T["rows"] - (r + 60))))
    s.pin(float(s.T["rows"][k]), float(s.T["x"][k]), panel_x=True)
    p = s.progress(); assert p["settled"] and p["last"]["changed_ft"] <= p["small_ft"]


def test_session_and_training_keep_picks(project, tmp_path):
    from pylogdigitizer.assisted_tracing import AssistedSession
    s = _session(project); r = _wrong_row(s)
    sp = s.check_spots()[0]; s.answer_spot(sp["id"], "skip")
    s.pin(r, float(xa(r))); s.add_stroke([(r + 300, float(xa(r + 300))), (r + 400, float(xa(r + 400)))])
    p = s.save_session(tmp_path / "s.json"); d = json.loads(p.read_text(encoding="utf-8"))
    assert d["version"] == 2 and len(d["strokes"]) == 1 and d["decisions"][0]["choice"] == "skip"
    s2 = AssistedSession.from_session_file(p)
    assert s2.anchors == s.anchors and s2.strokes == s.strokes and s2.decisions == s.decisions
    # reload re-traces in one pass; incremental local re-traces may differ by one DP column on a few rows
    d = np.abs(s2.T["x"] - s.T["x"]); assert d.max() <= s.T["fx"] and (d > 0).mean() < 0.03
    out = s.save_training(tmp_path / "corr")
    meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
    assert meta["picks"] == [list(a) for a in s.anchors] and meta["n_strokes"] == 1 and meta["decisions"][0]["choice"] == "skip"


def test_cursor_circle_only_changes_rows_inside(project):
    s = _session(project); x0 = s.T["x"].copy(); rows = np.asarray(s.T["rows"], float)
    r = _wrong_row(s); rad = 80.0
    out = s.circle_retrace(r, float(xa(r)), radius_px=rad, through=True)
    lo, hi = out["sheet_rows"]
    outside = (rows < lo) | (rows > hi)
    assert np.array_equal(s.T["x"][outside], x0[outside])                   # nothing outside the circle moved
    inside = (rows >= r - rad / 3) & (rows <= r + rad / 3)
    assert np.median(np.abs(s.T["x"][inside] - xa(rows[inside]))) < 10      # pulled onto the wanted curve
    assert s.circles and s.undo() == "circle" and np.array_equal(s.T["x"], x0) and s.circles == []
    s.circle_retrace(r, float(xa(r)), radius_px=rad, through=True); x1 = s.T["x"].copy()
    from pylogdigitizer.assisted_tracing import AssistedSession
    import json, tempfile, os
    f = os.path.join(tempfile.mkdtemp(), "s.json"); open(f, "w", encoding="utf-8").write(json.dumps(s.session_dict(), default=str))
    s2 = AssistedSession.from_session_file(f)
    assert np.allclose(s2.T["x"], x1, equal_nan=True)                       # replayed from the session file


def test_node_snap_is_local_instant_and_snaps_to_ink(project):
    import time, json, os, tempfile
    s = _session(project); x0 = s.T["x"].copy(); rows = np.asarray(s.T["rows"], float)
    r = _wrong_row(s); rad = 80.0
    t = time.perf_counter()
    out = s.node_snap(r, float(xa(r)) + 3.0, radius_px=rad)       # dropped a few px off the ink
    assert time.perf_counter() - t < 0.5                          # no DP / model re-run
    lo, hi = out["sheet_rows"]
    outside = (rows < lo) | (rows > hi)
    assert np.array_equal(s.T["x"][outside], x0[outside])          # reconnects; nothing outside moves
    near = np.abs(rows - r) <= 3 * s.T["fy"]                          # at the node: on the wanted curve's ink
    assert np.median(np.abs(s.T["x"][near] - xa(rows[near]))) < 8
    inside = (rows > lo) & (rows < hi)                                 # one node = straight reconnect to the
    k = np.flatnonzero(inside)                                         # trace above/below: monotone legs, no jumps
    assert np.abs(np.diff(s.T["x"][k])).max() < rad
    assert s.undo() == "node" and np.array_equal(s.T["x"], x0) and s.nodes == []
    s.node_snap(r, float(xa(r)), radius_px=rad); x1 = s.T["x"].copy()
    from pylogdigitizer.assisted_tracing import AssistedSession
    f = os.path.join(tempfile.mkdtemp(), "s.json"); open(f, "w", encoding="utf-8").write(json.dumps(s.session_dict(), default=str))
    assert np.allclose(AssistedSession.from_session_file(f).T["x"], x1, equal_nan=True)


def test_hidden_interval_is_null_and_a_tricky_spot(project, tmp_path):
    """A stretch where the curve's ink is hidden under another curve: the trace stays connected, the
    values (and the LAS) are null there, Trace and fix lists it, and answers / undo / reload work."""
    from pylogdigitizer.assisted_tracing import AssistedSession
    from pylogdigitizer.las_export import read_las
    s = _session(project); x_before = s.T["x"].copy()
    s.set_hidden_interval(1500, 1200)                                    # order does not matter
    R = s.result(); m = (R["rows"] >= 1200) & (R["rows"] <= 1500)
    assert np.isnan(R["value"][m]).all() and np.isfinite(R["value"][~m]).mean() > 0.95
    assert np.array_equal(s.T["x"], x_before)                            # the line itself is unchanged
    hid = [p for p in s.check_spots() if p["kind"] == "hidden"]
    assert len(hid) == 1 and {c["id"] for c in hid[0]["choices"]} == {"null", "trace"}
    assert s.overlay()["hidden_intervals"] == [[1200.0, 1500.0]]
    g, v = s.resampled(0.5); gm = (g >= R["depth"][m].min() + 1) & (g <= R["depth"][m].max() - 1)
    assert gm.any() and np.isnan(v[gm]).all()
    las = read_las(s.export_las(tmp_path / "h.las")).df()["GR"]
    assert las.loc[R["depth"][m].min() + 1:R["depth"][m].max() - 1].isna().all()
    d = json.loads(s.save_session(tmp_path / "h.json").read_text(encoding="utf-8"))
    assert d["hidden_intervals"] == [[1200.0, 1500.0]]
    s2 = AssistedSession.from_session_file(tmp_path / "h.json")
    assert s2.hidden_intervals == s.hidden_intervals and np.isnan(s2.result()["value"][m]).all()
    s.answer_spot(hid[0]["id"], "null")                                  # keep null: asked no more
    assert s.hidden_intervals and not [p for p in s.check_spots() if p["kind"] == "hidden"]
    s.undo(); hid = [p for p in s.check_spots() if p["kind"] == "hidden"]
    s.answer_spot(hid[0]["id"], "trace")                                 # "it is this curve": read it
    assert s.hidden_intervals == [] and np.isfinite(s.result()["value"][m]).all()
    s.undo(); assert s.hidden_intervals == [(1200.0, 1500.0)] and np.isnan(s.result()["value"][m]).all()
    s.clear_hidden_intervals()
    assert s.hidden_intervals == [] and np.isfinite(s.result()["value"][m]).all()
    assert not [p for p in s.check_spots() if p["kind"] == "hidden"]


def test_mark_rows_wrapped_and_no_curve(project):
    """Marked depth ranges: wrapped past right adds one scale width (150), past left subtracts it,
    no curve gives null; outside the marks nothing changes; marks round-trip and clear."""
    from pylogdigitizer.assisted_tracing import AssistedSession, SessionError
    from pylogdigitizer import workflows as wf
    s = _session(project); v0 = np.array(s.values, float); rows = s.T["rows"]
    s.mark_rows(1000, 1100, "wrapped_right"); s.mark_rows(1500, 1400, "wrapped_left"); s.mark_rows(2000, 2100, "no_curve")
    v = np.asarray(s.values, float)
    a = (rows >= 1000) & (rows <= 1100); b = (rows >= 1400) & (rows <= 1500); c = (rows >= 2000) & (rows <= 2100)
    assert np.allclose(v[a], v0[a] + 150) and np.allclose(v[b], v0[b] - 150) and np.isnan(v[c]).all()
    rest = ~(a | b | c)
    assert np.allclose(v[rest], v0[rest], equal_nan=True)
    d, vv = wf.color_curve_values(s)
    assert np.isnan(vv[c]).all() and np.allclose(vv[a], v0[a] + 150)
    with pytest.raises(SessionError):
        s.mark_rows(0, 10, "sideways")
    s2 = AssistedSession.from_session_file(s.save_session(project / "marks.session.json"))
    assert s2.marks == s.marks and np.isnan(np.asarray(s2.values, float)[c]).all()
    s.clear_marks(); assert np.allclose(np.asarray(s.values, float), v0, equal_nan=True)
