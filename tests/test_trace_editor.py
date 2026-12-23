# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Curve editor (pylogdigitizer-editor), app traces saved in the .pld, and the batch command."""
import time

import numpy as np
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from pylogdigitizer.project import open_project
from pylogdigitizer.project.notebook_editor import TraceEditor
from pylogdigitizer.project.pipeline import put_mask

H, W = 3000, 320
xa = lambda r: 90 + 45 * np.sin(np.asarray(r) / 150)


def make_well(path, name="W1", curves=("GR", "DT"), n=2400, mask=True):
    """A small project with stored stage-B traces (one gap and one excursion per curve), made without any scan."""
    d = 1000 + np.arange(n) * 0.25; width = 200
    with open_project(path, well=name) as st:
        for k, cn in enumerate(curves):
            v = 75 + 35 * np.sin(d / 18 + k) + 8 * np.sin(d / 3.1)
            v[800:830] = np.nan; v[1500:1540] += 60
            key = f"s1/{cn}"
            st.put_array(f"B/{key}/depth", d); st.put_array(f"B/{key}/value", v)
            st.put_array(f"B/{key}/source", np.where(np.isfinite(v), 0.0, np.nan))
            if mask:
                x = np.clip(v / 150 * width, 0, width - 1); m = np.zeros((n, width), bool)
                ok = np.isfinite(x); m[np.flatnonzero(ok), x[ok].astype(int)] = True
                st.put_array(f"B/{key}/x", x); st.put_array(f"B/{key}/prow", np.arange(n, dtype=float)); put_mask(st, f"B/{key}/clean", m)
            st.put_curve("s1", cn, unit="API", panel_scale=dict(left=0.0, right=150.0, type="linear", backup=None, wrap_side=None),
                         panel_width=width, n=n, traced=int(np.isfinite(v).sum()), depth_top=float(d[0]), depth_bottom=float(d[-1]), notes=[])
            st.set_stage("B", key, "done")
    return path


def las_curve(path, name):
    from pylogdigitizer.las_export import read_las
    las = read_las(path)
    return np.asarray(las.index, float), np.asarray(las[name], float)


def test_editor_edit_save_updates_las_and_revert(tmp_path):
    pld = make_well(tmp_path / "W1.pld"); out = tmp_path / "edited_las"
    ed = TraceEditor(pld, curve="GR", panel=False)
    try:
        auto = ed.v0.copy(); assert ed.las_is_current() and ed.edit_count() == 0
        assert ed.spots(), "the excursion is a problem spot"
        ed.add_point(1050.0, 140.0, effect_ft=4.0, method="drag")
        ed.add_range("void", 1100.0, 1110.0)
        cur = ed.current(); k = int(np.argmin(np.abs(ed.d - 1050))); k2 = int(np.argmin(np.abs(ed.d - 1105)))
        assert cur[k] == 140.0 and np.isnan(cur[k2]) and np.array_equal(ed.v0, auto, equal_nan=True)   # the auto trace is never changed
        assert not ed.las_is_current()
        res = ed.save_apply(las_dir=out)
        assert not any(r["failed"] for r in res.values()) and ed.las_is_current()
        g, v = las_curve(out / "W1.las", "GR")
        assert abs(v[np.argmin(np.abs(g - 1050))] - 140.0) < 1e-3 and np.isnan(v[np.argmin(np.abs(g - 1105))])
        assert ed.revert_all() == 2 and not ed.las_is_current() and ed.edit_count() == 0     # revert: one undo step
        assert np.array_equal(ed.current(), auto, equal_nan=True)
        ed.save_apply(las_dir=out)
        g, v = las_curve(out / "W1.las", "GR"); assert v[np.argmin(np.abs(g - 1050))] != 140.0 and np.isfinite(v[np.argmin(np.abs(g - 1105))])
        assert ed.undo() == "delete" and ed.edit_count() == 2
    finally:
        ed.close()


def test_retrace_anchor_uses_stored_track_image(tmp_path):
    ed = TraceEditor(make_well(tmp_path / "W1.pld", curves=("GR",)), panel=False)
    try:
        ed.add_point(1510.0, 80.0, effect_ft=5.0, method="retrace")
        cur = ed.current(); assert np.isfinite(cur).sum() > 0 and ed._clean is not None
        ed.clear(); ed.current(); assert ed._clean is None            # the (large) image mask is released when no re-trace needs it
    finally:
        ed.close()


def test_reviewed_counter_and_well_list(tmp_path):
    from pylogdigitizer.trace_editor_app.well_index import WellIndex
    make_well(tmp_path / "A.pld", "A"); make_well(tmp_path / "sub" / "B.pld", "B", curves=("GR",))
    (tmp_path / "A_cache").mkdir(); make_well(tmp_path / "A_cache" / "skip.pld", "skip")
    (tmp_path / "edited_las").mkdir(); make_well(tmp_path / "edited_las" / "skip2.pld", "skip2")
    try:
        (tmp_path / "link.pld").symlink_to(tmp_path / "A.pld")                       # links are not followed
    except OSError:
        pass
    idx = WellIndex(tmp_path); rows = {r["name"]: r for r in idx.listing()}
    assert set(rows) == {"A", "B"} and rows["A"]["curves"] == 2 and rows["A"]["reviewed"] == 0 and rows["B"]["rel"] == "sub/B.pld"
    ed = TraceEditor(tmp_path / "A.pld", panel=False)
    ed.mark_reviewed(); assert ed.reviewed_ids() == {"s1/DT"}
    ed.close(); idx.forget("A.pld")
    r = idx.summary("A.pld"); assert (r["reviewed"], r["curves"], r["pct"]) == (1, 2, 50)


def test_well_list_never_reads_curve_data(tmp_path, monkeypatch):
    from pylogdigitizer.project.store import ProjectStore
    from pylogdigitizer.trace_editor_app.well_index import WellIndex
    make_well(tmp_path / "A.pld", "A")
    monkeypatch.setattr(ProjectStore, "get_array", lambda *a, **k: (_ for _ in ()).throw(AssertionError("curve data read")))
    assert WellIndex(tmp_path).listing()[0]["curves"] == 2


def test_decimate_keeps_spikes_and_breaks_at_gaps():
    from pylogdigitizer.trace_editor_app.curve_view import decimate, window
    d = np.arange(100000) * 0.1; v = np.sin(d / 50) * 10; v[50000] = 500.0; v[20000:30000] = np.nan
    dd, vv = decimate(d, v, 900)
    assert len(dd) < 1500 and np.nanmax(vv) == 500.0
    gap = (dd > 2000) & (dd < 3000); assert np.isnan(vv[gap]).all() and gap.sum() >= 1                 # the empty stretch stays a break
    assert np.array_equal(decimate(d[:50], v[:50], 900)[1], v[:50], equal_nan=True)                      # short curves are not thinned
    sl = window(d, 100.0, 200.0); assert d[sl][0] <= 100 and d[sl][-1] >= 200 and len(d[sl]) < 1100


def api_save(c):
    jid = c.post("/editor/api/save").json()["job"]["id"]
    while (j := c.get(f"/shell/api/jobs/{jid}").json())["state"] == "running":
        time.sleep(0.05)
    assert j["state"] == "done", j
    return j


def test_editor_http_flow_writes_only_pld_and_edited_las(tmp_path):
    from pylogdigitizer.trace_editor_app import create_app
    make_well(tmp_path / "W1.pld"); make_well(tmp_path / "W2.pld", "W2", curves=("GR",))
    before = {p.name for p in tmp_path.rglob("*")}
    c = TestClient(create_app(str(tmp_path)), base_url="http://127.0.0.1")
    assert c.get("/").status_code == 200 and "Save and update LAS" in c.get("/").text and c.get("/editor/static/editor.js").status_code == 200
    ws = c.get("/editor/api/wells").json()["wells"]; assert [w["name"] for w in ws] == ["W1", "W2"]
    assert c.post("/editor/api/undo").status_code == 400                                               # nothing open yet
    s = c.post("/editor/api/open", json={"id": "W1.pld"}).json(); assert s["n_curves"] == 2 and s["can_retrace"] and s["spots"]
    top, base = s["range"]
    v = c.get("/editor/api/view", params=dict(top=top, bottom=base, px=300)).json()
    assert len(v["cur"]["d"]) < 1500 < len(s["curves"]) + 2400 and None in v["cur"]["v"]              # thinned for the screen, the gap is a break
    r = c.post("/editor/api/edit", json=dict(tool="drag", depth=1050.0, value=140.0, effect_ft=4.0)).json()
    assert r["n_edits"] == 1 and r["can_undo"] and not r["las_current"]
    v = c.get("/editor/api/view", params=dict(top=1040, bottom=1060, px=300)).json(); assert any(x is not None for x in v["edited"]["v"])
    assert c.post("/editor/api/edit", json=dict(tool="void", depth=1100.0, depth_end=1110.0)).json()["n_edits"] == 2
    assert c.post("/editor/api/edit", json=dict(tool="delete", depth=1105.0, tol_ft=1.0)).json()["n_edits"] == 1
    assert c.post("/editor/api/edit", json=dict(tool="delete", depth=1400.0, tol_ft=1.0)).status_code == 400
    assert c.post("/editor/api/edit", content='{"tool":"anchor","depth":NaN,"value":1}', headers={"content-type": "application/json"}).status_code == 400
    assert c.post("/editor/api/review", json={"done": True}).json()["reviewed"] == 1
    j = api_save(c); assert j["result"]["las"] == "edited_las/W1.las" and j["N"] == 4 and j["pct"] == 100
    g, gv = las_curve(tmp_path / "edited_las" / "W1.las", "DT"); assert abs(gv[np.argmin(np.abs(g - 1050))] - 140.0) < 1e-3
    assert c.get("/editor/api/state").json()["las_current"]
    c.post("/editor/api/open", json={"id": "W2.pld"}); assert c.get("/editor/api/state").json()["well"]["name"] == "W2"   # switching frees W1
    new = {p.name for p in tmp_path.rglob("*")} - before
    assert {n for n in new if not n.endswith(("-wal", "-shm"))} <= {"edited_las", "W1.las", "W1_cache", "W2_cache"}
    assert c.post("/editor/api/open", json={"id": "../../etc/passwd"}).status_code == 404
    assert c.post("/editor/api/open", json={"id": "W1.pld"}, headers={"origin": "http://evil.example"}).status_code == 403


def test_old_project_without_traces_is_listed_but_not_opened(tmp_path):
    from pylogdigitizer.trace_editor_app import create_app
    with open_project(tmp_path / "OLD.pld", well="OLD") as st:                    # as the app wrote it before: fixes only
        st.add_anchor("GR", 1500.0, 80.0, effect_ft=2.0)
    c = TestClient(create_app(str(tmp_path)), base_url="http://127.0.0.1")
    w = c.get("/editor/api/wells").json()["wells"][0]; assert w["curves"] == 0 and w["edits"] == 1
    r = c.post("/editor/api/open", json={"id": "OLD.pld"}); assert r.status_code == 400 and "no stored traces" in r.json()["detail"]
    with open_project(tmp_path / "OLD.pld") as st:
        assert len(st.list_anchors("GR")) == 1                                       # untouched


# ---------------------------------------------------------------- the app saves its traces
@pytest.fixture(scope="module")
def app_project(tmp_path_factory):
    import cv2
    from PIL import Image
    from pylogdigitizer.las_export import write_las
    root = tmp_path_factory.mktemp("apptrace")
    d = root / "example_data" / "SYN_1"; d.mkdir(parents=True)
    img = np.full((H, W), 255, np.uint8); r = np.arange(H)
    cv2.polylines(img, [np.c_[xa(r), r].astype(np.int32).reshape(-1, 1, 2)], False, 0, 6)
    Image.fromarray(img).save(d / "syn.tif")
    depth = 1000 + np.arange(0, 300, 0.5)
    write_las(d / "syn.las", depth, {"GR": xa((depth - 1000) * 10) / W * 150}, units={"GR": "API"})
    with open_project(root / "projects" / "SYN_1.pld", well="SYN_1") as st:          # a project of the earlier kind: one fix, no trace
        st.add_anchor("GR", 1100.0, 60.0, effect_ft=2.0, method="drag")
    return root


def wait(c, r):
    assert r.status_code == 200, r.text
    jid = r.json()["job"]["id"]
    while (j := c.get(f"/shell/api/jobs/{jid}").json())["state"] == "running":
        time.sleep(0.05)
    assert j["state"] == "done", j
    return j


def test_app_saves_its_trace_and_the_editor_opens_it(app_project, tmp_path):
    from pylogdigitizer.app import create_app
    root = app_project; pld = root / "projects" / "SYN_1.pld"
    app = create_app(str(root)); app.state.testing = True; app.state.auto_straighten = False
    c = TestClient(app, base_url="http://127.0.0.1")
    j = wait(c, c.post("/app/api/open", json=dict(scan="example_data/SYN_1/syn.tif", well="SYN_1", curve="GR", auto_layout=False,
                                                  settings=dict(scale=[0, 150], trace_kw={"straight_len": 0}))))
    sid = j["result"]["sid"]; A = lambda p: f"/app/api/{sid}{p}"
    wait(c, c.post(A("/section"), json={"box": [0, W], "rows": [0, H]}))
    wait(c, c.post(A("/depth"), json={"mode": "labels", "labels": [[0, 1000], [H, 1300]]}))
    with open_project(pld) as st:
        assert not st.has_array("B/syn/GR/depth") and len(st.list_anchors("GR")) == 1        # tracing alone writes nothing
    p = c.post(A("/fix/to_project")); assert p.status_code == 200, p.text                    # the shared curve view stores the trace
    with open_project(pld) as st:
        assert st.has_array("B/syn/GR/depth") and st.stage("B", "syn/GR")["status"] == "done"
        d, v, x = st.get_array("B/syn/GR/depth"), st.get_array("B/syn/GR/value"), st.get_array("B/syn/GR/x")
        assert len(d) == len(v) == len(x) and np.isfinite(v).sum() > 100 and st.has_array("B/syn/GR/clean")
        k = int(np.argmin(np.abs(d - 1180))); auto180 = v[k]
        assert st.curve("syn/GR")["info"]["app"] and not st.curve("syn/GR")["info"]["has_fixes"]   # the plain auto trace
        assert st.curve("syn/GR")["info"]["traced"] > 100
        n_fix = len(st.list_anchors("GR"))                              # the app session had no fixes: the stored ones follow the session
    with open_project(pld) as st:
        st.add_anchor("GR", 1200.0, 140.0, effect_ft=2.0, method="drag")
    with open_project(pld) as st:
        assert st.get_array("B/syn/GR/value")[k] == auto180 and len(st.list_anchors("GR")) == n_fix + 1  # fixes become anchors, the trace stays
    r = c.post(A("/export/las")); assert r.status_code == 200 and (root / "projects" / "SYN_1.pld").exists()
    ed = TraceEditor(pld, panel=False)                                                        # the editor reads the app's trace like a pipeline one
    try:
        assert ed.queue[0]["name"] == "GR" and ed.info["app"] and np.isfinite(ed.v0).sum() > 100
        cur = ed.current(); assert np.isfinite(cur).sum() > 100 and not np.array_equal(cur, ed.v0, equal_nan=True)   # the stored fixes apply
        ed.save_apply(las_dir=tmp_path / "las"); g, v = las_curve(tmp_path / "las" / "SYN_1.las", "GR"); assert np.isfinite(v).sum() > 50
    finally:
        ed.close()


# ---------------------------------------------------------------- batch
def test_batch_finds_scans_and_skips_done(tmp_path, monkeypatch):
    from pylogdigitizer.project import batch_wells as bw
    for n in ("W1.tif", "W2.TIFF", "W3.pdf", "notes.txt", ".hidden.tif"):
        (tmp_path / n).write_bytes(b"x")
    (tmp_path / "sub").mkdir(); (tmp_path / "sub" / "W4.tif").write_bytes(b"x")
    assert list(bw.find_scans(tmp_path)[0]) == ["W1", "W2", "W3"] and list(bw.find_scans(tmp_path, recursive=True)[0]) == ["W1", "W2", "W3", "W4"]
    got, missing = bw.find_scans(tmp_path, ["w2", "W3.pdf", "nope"]); assert list(got) == ["W2", "W3"] and missing == ["nope"]
    calls, done, lines = [], set(), []

    def fake(scan, pld, name, redo=False, report=None):
        calls.append(name)
        if name == "W2":
            raise RuntimeError("bad scan")
        done.add(name); return ""
    monkeypatch.setattr(bw, "digitize_well", fake); monkeypatch.setattr(bw, "is_done", lambda pld, scan: pld.stem in done)
    res = bw.batch_digitize(tmp_path, tmp_path / "out", say=lines.append)
    assert res["done"] == ["W1", "W3"] and list(res["failed"]) == ["W2"] and "RuntimeError: bad scan" in res["failed"]["W2"]   # one failure never stops the run
    assert lines[0].startswith("1 / 3 (33%)") and any(l.startswith("3 / 3 (100%)") for l in lines)
    assert "W2" in (tmp_path / "out" / "batch_errors.log").read_text(encoding="utf-8")
    calls.clear(); bw.batch_digitize(tmp_path, tmp_path / "out", say=lambda s: None); assert calls == ["W2"]                  # done wells are skipped
    calls.clear(); bw.batch_digitize(tmp_path, tmp_path / "out", redo=True, say=lambda s: None); assert calls == ["W1", "W2", "W3"]


def test_batch_cli_and_console_scripts(tmp_path):
    import pathlib
    tomllib = pytest.importorskip("tomllib")
    from pylogdigitizer.cli import main
    assert main(["batch", str(tmp_path)]) == 0                                                      # nothing to do is not an error
    scripts = tomllib.loads((pathlib.Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))["project"]["scripts"]
    assert scripts["pylogdigitizer-editor"] == "pylogdigitizer.trace_editor_app:main"


# ---------------------------------------------------------------- the shared curve view: dots, layers, app link
def test_curve_view_dots_layers_and_handles(tmp_path):
    from pylogdigitizer.trace_editor_app import create_app
    make_well(tmp_path / "W1.pld")
    c = TestClient(create_app(str(tmp_path)), base_url="http://127.0.0.1")
    s = c.post("/editor/api/open", json={"id": "W1.pld"}).json()
    assert s["layers"]["nogrid"] and not s["layers"]["original"] and s["width"] == 200 and s["ppf"] > 0 and s["dots"] == []
    top, base = s["range"]
    img = c.get("/editor/api/layer", params=dict(kind="nogrid", top=top, bottom=base, w=400, h=300))
    assert img.status_code == 200 and img.headers["content-type"] == "image/png" and float(img.headers["x-top"]) <= float(img.headers["x-bottom"])
    assert c.get("/editor/api/layer", params=dict(kind="original", top=top, bottom=base, w=400, h=300)).status_code == 404
    v = c.get("/editor/api/view", params=dict(top=1040, bottom=1060, px=300, spacing=1.0)).json()
    assert v["handles"] and all(1039 <= h[0] <= 1061 and 0 <= h[1] <= 200 for h in v["handles"])                              # data points are pixels of the track
    r = c.post("/editor/api/edit", json=dict(tool="dot", depth=1050.0, x=150.0, method="drag", window=3.0, spacing=1.0, snap=False)).json()
    assert r["n_edits"] == 1 and len(r["dots"]) == 1 and r["dots"][0]["method"] == "drag"
    did = r["dots"][0]["id"]
    r = c.post("/editor/api/edit", json=dict(tool="move", id=did, depth=1052.0, x=160.0, snap=False)).json()
    assert r["dots"][0]["x"] == 160.0 and abs(r["dots"][0]["depth"] - 1050.0) < 1e-6      # a drag dot slides along its own row
    assert c.post("/editor/api/edit", json=dict(tool="remove", id=did)).json()["n_edits"] == 0
    assert c.post("/editor/api/undo").json()["n_edits"] == 1                                            # a removed dot comes back with undo
    assert c.post("/editor/api/edit", json=dict(tool="remove", id=987654)).status_code == 400


def test_rectify_in_row_blocks_is_identical_to_one_pass():
    import cv2
    from pylogdigitizer.grid_rectify import Lattice, rectify_image
    rng = np.random.default_rng(3); Hh, Ww = 700, 300
    u = np.linspace(0, Ww - 1, 6); v = np.linspace(0, Hh - 1, 9)
    X = np.tile(u, (9, 1)) + rng.normal(0, 2, (9, 6)); Y = np.tile(v[:, None], (1, 6)) + rng.normal(0, 2, (9, 6))
    lat = Lattice(X, Y, u, v, (Hh, Ww)); img = rng.random((Hh, Ww)) > 0.9
    vv, uu = np.mgrid[0:Hh, 0:Ww].astype(np.float32); mx, my = lat.to_sheet(uu, vv)
    ref = cv2.remap(img.astype(np.uint8) * 255, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 127
    assert np.array_equal(rectify_image(img, lat), ref)


def test_app_fix_step_uses_the_curve_view_and_takes_its_dots_back(app_project):
    from pylogdigitizer.app import create_app
    root = app_project
    app = create_app(str(root)); app.state.testing = True; app.state.auto_straighten = False
    c = TestClient(app, base_url="http://127.0.0.1")
    j = wait(c, c.post("/app/api/open", json=dict(scan="example_data/SYN_1/syn.tif", well="SYN_1", curve="GR", auto_layout=False,
                                                  settings=dict(scale=[0, 150], trace_kw={"straight_len": 0}))))
    sid = j["result"]["sid"]; A = lambda p: f"/app/api/{sid}{p}"
    wait(c, c.post(A("/section"), json={"box": [0, W], "rows": [0, H]}))
    wait(c, c.post(A("/depth"), json={"mode": "labels", "labels": [[0, 1000], [H, 1300]]}))
    p = c.post(A("/fix/to_project")).json(); assert p["curve"] == "GR" and p["id"].endswith(".pld")
    B = "/app/cv/editor/api/"
    s = c.post(B + "open", json={"id": p["id"]}).json()
    assert s["layers"]["nogrid_faint"] and s["layers"]["straight"] and s["layers"]["nogrid"]            # the scan's own layers come with the trace
    top, bot = s["range"]
    assert c.get(B + "layer", params=dict(kind="straight", top=top, bottom=bot, w=300, h=300)).status_code == 200
    assert s["layers"]["original"] and c.get(B + "layer", params=dict(kind="original", top=top, bottom=bot, w=300, h=300)).status_code == 200   # the unstraightened scan, read lazily
    assert s["start"] is not None and top <= s["start"] <= bot                                              # opens on the curve, not on the header
    n0 = len(c.post(A("/fix/from_project")).json()["changed"]); assert n0 == 0                           # nothing edited yet: nothing to take back
    r = c.post(B + "edit", json=dict(tool="dot", depth=1150.0, x=60.0, method="drag", window=3.0, spacing=1.0, snap=False)).json()
    assert r["n_edits"] == 1
    back = c.post(A("/fix/from_project")).json(); assert back["changed"] == ["GR"] and back["n_anchors"] + back["n_strokes"] >= 1
    assert c.post(A("/fix/from_project")).json()["changed"] == []                                         # now the same on both sides
    c.post(B + "undo"); back = c.post(A("/fix/from_project")).json()
    assert back["changed"] == ["GR"] and back["n_anchors"] == 0 and back["n_strokes"] == 0                 # an undone dot leaves the session too
    app.state.cv_app.state.close_editor()
