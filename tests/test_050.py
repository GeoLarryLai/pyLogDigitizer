# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""0.5.0: straighten crooked scans, one value per depth for drawn fixes, training data, trainable
segmenter models, line-style tags, and their app routes."""
import hashlib, json, time
import numpy as np
import pytest

from pylogdigitizer import straighten as sg, seg_models as sm, depth_calibration as dc
from pylogdigitizer.assisted_tracing import one_value_per_row
from pylogdigitizer.grid_rectify import synthetic_grid


def _rotated_grid(deg=1.2, H=2400, W=900, step=40):
    """Bool image of a regular grid turned by ``deg`` (a real-looking crooked scan, analytic truth)."""
    import cv2
    img = np.zeros((H, W), np.uint8)
    for x in range(60, W - 60, step):
        img[:, x:x + 2] = 1
    for y in range(60, H - 60, step // 2):
        img[y, 40:W - 40] = 1
    M = cv2.getRotationMatrix2D((W / 2, H / 2), deg, 1.0)
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_NEAREST) > 0


def test_line_angle_finds_tilt():
    ys = np.repeat(np.arange(400.0), 3); xs = np.tile([100.0, 160.0, 220.0], 400) + np.tan(np.deg2rad(1.3)) * (ys - 200)
    a, st = sg.line_angle(ys, xs)
    assert abs(a - 1.3) < 0.03 and st > 2


def test_straighten_rotated_grid_without_model():
    ink = _rotated_grid(1.2)
    lat, m = sg.detect(ink, model=None)
    before = sg.summary(m)
    assert 1.0 < before["track_lines"]["median"] < 1.4 and 1.0 < before["depth_lines"]["median"] < 1.4
    after = sg.summary(sg.measure(sg.warp(ink, lat), model=None))
    assert after["track_lines"]["max"] < 0.25 and after["depth_lines"]["max"] < 0.25
    assert lat.shape[0] >= ink.shape[0] and lat.shape[1] >= ink.shape[1]      # padded, nothing cut off


def test_straighten_bent_grid_piecewise():
    ink, true_lat, _ = synthetic_grid(H=2400, W=700, amp=10.0, shear=0.015, seed=3)
    lat, m = sg.detect(ink, model=None, every=500)
    assert sg.summary(m)["track_lines"]["max"] > 0.6
    after = sg.summary(sg.measure(sg.warp(ink, lat), model=None, every=500))
    assert after["track_lines"]["p95"] < 0.35


def test_straighten_with_bundled_segmenter():
    pytest.importorskip("onnxruntime")
    ink = _rotated_grid(-0.9, H=1200, W=600)
    lat, m = sg.detect(ink, model="default")
    assert abs(np.nanmedian(m["av"]) - np.nanmedian(-m["ah"])) < 0.3    # a rotation: both tilts agree
    assert not sg.is_flat(lat) and sg.is_flat(sg.identity(ink.shape))


def test_guide_edits():
    lat = sg.identity((1000, 400), rows=3, cols=3)
    lat2 = sg.add_row(lat, 200, 610)
    assert lat2.X.shape == (4, 3) and np.allclose(lat2.to_sheet(np.array([123.0]), np.array([777.0])),
                                                  lat.to_sheet(np.array([123.0]), np.array([777.0])))   # adding moves nothing
    lat3 = sg.add_col(lat2, 90, 300); assert lat3.X.shape == (4, 4)
    lat4 = sg.move_node(lat3, 1, 1, lat3.X[1, 1] + 5, lat3.Y[1, 1])
    assert lat4.X[1, 1] == lat3.X[1, 1] + 5 and not sg.is_flat(lat4)
    assert sg.delete_col(sg.delete_row(lat4, 1), 1).X.shape == (3, 3)
    with pytest.raises(ValueError):
        sg.delete_row(sg.delete_row(lat, 0), 0)


def test_straighten_file_keeps_1bit(tmp_path):
    from PIL import Image
    ink = _rotated_grid(1.0, H=800, W=400)
    Image.fromarray(~ink).save(tmp_path / "s.tif", dpi=(300, 300))
    lat, _ = sg.detect(ink, model=None)
    out = sg.straighten_file(tmp_path / "s.tif", tmp_path / "out.tif", lat)
    im = Image.open(out)
    assert im.mode == "1" and im.size == (lat.shape[1], lat.shape[0])
    a = np.asarray(im.convert("L")) < 128                 # the padded border is paper, not ink
    assert a[:, :3].mean() < 0.05 and a[:, -3:].mean() < 0.05 and a[-3:].mean() < 0.05


def test_one_value_per_row_backtracking():
    # down 0 -> 10 at x=5, back up to row 4 at x=9, down again to 12 at x=9: rows 4..12 keep the last pass
    pts = one_value_per_row([(0, 5), (10, 5), (4, 9), (12, 9)])
    rows = [r for r, _ in pts]; xs = dict(pts)
    assert rows == list(range(13)) and xs[2] == 5 and all(xs[r] == 9 for r in range(4, 13))
    p2 = one_value_per_row([(0.4, 1), (6.1, 7)], step=2, offset=1)
    assert [r for r, _ in p2] == [1, 3, 5, 7] and len({r for r, _ in p2}) == 4


def test_label_from_fix_and_sample_roundtrip(tmp_path):
    ink = np.zeros((300, 120), bool); ink[:, 60:63] = True; ink[100, :] = True
    lab0 = np.where(ink, 1, 0).astype(np.uint8)                          # model said "grid" everywhere
    rows = np.arange(300.0); xs = np.full(300, 61.0)
    lab = sm.label_from_fix(ink, lab0, rows, xs)
    assert (lab[:, 60:63] == 2).all() and lab[100, 5] == 1 and (lab[~ink] == 0).all()
    d = sm.save_sample(tmp_path, ink, lab, dict(row=rows, x=xs, depth_ft=rows / 2, value=xs), dict(well="W 1", curve="GR",
                       line_style="dashed", overlaps=["SP"]))
    s = sm.load_sample(d)
    assert (s["ink"] == ink).all() and (s["label"] == lab).all() and s["meta"]["line_style"] == "dashed"
    assert sm.list_samples(tmp_path) == [d] and sm.data_summary(tmp_path)["line_styles"] == {"dashed": 1}
    with pytest.raises(ValueError):
        sm.save_sample(tmp_path, ink, lab, dict(row=rows, x=xs), dict(well="W", curve="GR", line_style="wavy"))
    p = sm.save_straighten_pair(tmp_path, ink, ink, sg.identity(ink.shape).to_dict(), dict(scan="s.tif"))
    assert (p / "lattice.json").exists() and sm.data_summary(tmp_path)["straighten_pairs"] == 1


def test_model_list_and_names(tmp_path):
    ms = sm.list_models(tmp_path)
    assert ms[0]["name"] == "base" and ms[0]["bundled"] and sm.model_path(tmp_path, None) == ms[0]["path"]
    with pytest.raises(ValueError):
        sm.new_model_dir(tmp_path, "base")
    with pytest.raises(FileNotFoundError):
        sm.model_path(tmp_path, "nope")


def test_fine_tune_saves_new_model_and_keeps_base(tmp_path):
    torch = pytest.importorskip("torch"); pytest.importorskip("onnx"); ort = pytest.importorskip("onnxruntime")
    from pylogdigitizer.seg_models.train import from_onnx, train_model
    base = sm.model_path(tmp_path, "base"); h0 = hashlib.sha256(open(base, "rb").read()).hexdigest()
    x = (np.random.default_rng(0).random((1, 1, 64, 64)) < 0.1).astype(np.float32)
    with torch.no_grad():
        y = from_onnx(base).eval()(torch.from_numpy(x)).numpy()
    assert np.abs(y - ort.InferenceSession(base).run(None, {"ink": x})[0]).max() < 1e-4      # exact weights
    for k in range(5):
        ink = np.zeros((300, 300), bool); ink[:, 40 + 30 * k:43 + 30 * k] = True; ink[::25, :] = True
        lab = np.where(ink, 1, 0).astype(np.uint8); lab[:, 40 + 30 * k:43 + 30 * k] = 2
        sm.save_sample(tmp_path, ink, lab, dict(row=[], x=[]), dict(well=f"W{k}", curve="GR"))
    meta = train_model(tmp_path, "mine", steps=3, batch=2)
    p = sm.model_path(tmp_path, "mine")
    assert meta["samples"] == 4 and meta["held_out"] == 1 and ort.InferenceSession(p).run(None, {"ink": x})[0].shape == (1, 4, 64, 64)
    assert [m["name"] for m in sm.list_models(tmp_path)] == ["base", "mine"]
    assert hashlib.sha256(open(base, "rb").read()).hexdigest() == h0                           # base never changed
    with pytest.raises(ValueError):
        train_model(tmp_path, "mine", steps=1)


# ----------------------------------------------------------------------------- app routes
def _wait(c, r):
    assert r.status_code == 200, r.text
    jid = r.json()["job"]["id"]
    while (j := c.get(f"/shell/api/jobs/{jid}").json())["state"] == "running":
        time.sleep(0.05)
    assert j["state"] == "done", j
    return j


@pytest.fixture(scope="module")
def crooked_app(tmp_path_factory):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from PIL import Image
    from pylogdigitizer.app import create_app
    root = tmp_path_factory.mktemp("crooked")
    d = root / "example_data" / "CROOKED_1"; d.mkdir(parents=True)
    ink = _rotated_grid(1.2, H=1600, W=500)
    r = np.arange(1600); x = (250 + 60 * np.sin(r / 120)).astype(int); ink[r, x] = ink[r, x + 1] = ink[r, x + 2] = True
    Image.fromarray(~ink).save(d / "crooked.tif")
    app = create_app(str(root)); app.state.testing = True; app.state.auto_straighten = False   # opened as loaded: the manual flow
    c = TestClient(app, base_url="http://127.0.0.1")
    j = _wait(c, c.post("/app/api/open", json=dict(scan="example_data/CROOKED_1/crooked.tif", well="CROOKED_1", curve="GR",
                                                   auto_layout=False, settings=dict(scale=[0, 150]))))
    return c, j["result"]["sid"], root


def test_app_opens_straightened(crooked_app):
    """By default a scan opens straightened (guides found, depth lines evenly spaced); the scan as
    loaded is only the 'before' view. ``straighten: false`` in the open request skips it."""
    from fastapi.testclient import TestClient
    from pylogdigitizer.app import create_app
    _, _, root = crooked_app
    app = create_app(str(root)); app.state.testing = True
    c = TestClient(app, base_url="http://127.0.0.1")
    body = dict(scan="example_data/CROOKED_1/crooked.tif", well="CROOKED_1", curve="GR", auto_layout=False, settings=dict(scale=[0, 150]))
    sid = _wait(c, c.post("/app/api/open", json=body))["result"]["sid"]
    st = c.get(f"/app/api/{sid}/straighten").json()
    assert st["applied"] and st["auto"] and st["even_depth"] and c.get(f"/app/api/{sid}/state").json()["straightened"]
    sid2 = _wait(c, c.post("/app/api/open", json=dict(body, straighten=False)))["result"]["sid"]
    assert not c.get(f"/app/api/{sid2}/straighten").json()["applied"]



def test_app_straighten_stage_views(crooked_app):
    """After straighten, each stage view (original, grid found, straightened, depth spacing
    evened, grid removed) is a PNG; before/after aliases still work; evened needs apply."""
    from fastapi.testclient import TestClient
    from PIL import Image
    import io
    from pylogdigitizer.app import create_app
    _, _, root = crooked_app
    app = create_app(str(root)); app.state.testing = True
    c = TestClient(app, base_url="http://127.0.0.1")
    body = dict(scan="example_data/CROOKED_1/crooked.tif", well="CROOKED_1", curve="GR",
                auto_layout=False, settings=dict(scale=[0, 150]))
    sid = _wait(c, c.post("/app/api/open", json=body))["result"]["sid"]
    st = c.get(f"/app/api/{sid}/straighten").json()
    assert st["applied"] and st["stages"] == ["original", "grid", "straightened", "evened", "grid_removed"]
    assert "max_move_px" in st and "n_even_lines" in st
    import numpy as np
    for w in ("original", "grid", "straightened", "evened", "grid_removed", "before", "after"):
        r = c.get(f"/app/api/{sid}/straighten/preview.png?which={w}&h=300")
        assert r.status_code == 200 and r.content[:4] == b"\x89PNG", w
        im = Image.open(io.BytesIO(r.content))
        assert im.size[1] == 300 and im.size[0] > 20, (w, im.size)
    for win in ("log", "full"):
        r = c.get(f"/app/api/{sid}/straighten/preview.png?which=straightened&h=300&window={win}")
        assert r.status_code == 200 and r.content[:4] == b"\x89PNG", win
        im = Image.open(io.BytesIO(r.content))
        assert im.size[1] == 300
        # area/grey downsample, not a nearest-neighbour field of bool dots
        assert len(np.unique(np.array(im.convert("L")))) > 8, win
    grid = np.array(Image.open(io.BytesIO(c.get(f"/app/api/{sid}/straighten/preview.png?which=grid&h=300").content)))
    chroma = np.abs(grid.astype(int) - grid.mean(-1, keepdims=True).astype(int)).max(-1)
    assert 0.02 < chroma.mean()  # detected printed lines, not only a coarse lattice
    ev = np.array(Image.open(io.BytesIO(c.get(f"/app/api/{sid}/straighten/preview.png?which=evened&h=300").content)))
    marked = (np.abs(ev.astype(int) - ev.mean(-1, keepdims=True).astype(int)).max(-1) > 25)
    assert marked.mean() < 0.12  # ticks, not a solid colour bar
    if ev.shape[1] > 40:
        assert marked[:, 30:].mean() < 0.05
    stw = c.get(f"/app/api/{sid}/straighten").json()
    assert stw.get("windows") and stw["windows"]["evened"]["r1"] > stw["windows"]["evened"]["r0"]
    r = c.get(f"/app/api/{sid}/straighten/preview/grid.dzi")
    assert r.status_code == 200 and b"<Image" in r.content and b"TileSize" in r.content
    lines = c.get(f"/app/api/{sid}/straighten/found_lines?which=grid").json()
    assert len(lines["depth"]) > 3 and len(lines["tracks"]) > 0
    evl = c.get(f"/app/api/{sid}/straighten/found_lines?which=evened").json()
    assert len(evl["depth"]) > 3 and len(evl["tracks"]) > 0
    assert evl.get("size") and evl["size"][0] > 0
    # a tile from the descriptor is a PNG
    from xml.etree import ElementTree as ET
    root = ET.fromstring(r.content)
    # file URL pattern: pick level 0 tile if present, else skip
    tile = c.get(f"/app/api/{sid}/straighten/preview/grid_files/0/0_0.png")
    if tile.status_code == 200:
        assert tile.content[:4] == b"\x89PNG"
    assert c.get(f"/app/api/{sid}/straighten/preview.png?which=nope").status_code == 400
    sid2 = _wait(c, c.post("/app/api/open", json=dict(body, straighten=False)))["result"]["sid"]
    _wait(c, c.post(f"/app/api/{sid2}/straighten/detect"))
    assert c.get(f"/app/api/{sid2}/straighten/preview.png?which=evened&h=300").status_code == 404
    assert c.get(f"/app/api/{sid2}/straighten/preview.png?which=grid&h=300").status_code == 200


def test_app_straighten_flow(crooked_app):
    c, sid, root = crooked_app
    assert c.get(f"/app/api/{sid}/straighten").json() == {"has": False, "applied": False, "model": "base"}
    assert c.post(f"/app/api/{sid}/straighten/edit", json={"op": "move", "i": 0, "j": 0}).status_code == 400
    _wait(c, c.post(f"/app/api/{sid}/straighten/detect"))
    st = c.get(f"/app/api/{sid}/straighten").json()
    assert st["has"] and st["auto"] and not st["flat"] and st["summary"]["depth_lines"]["median"] > 0.8
    x, y = st["nodes"][1][1]
    st2 = c.post(f"/app/api/{sid}/straighten/edit", json={"op": "add_row", "x": x, "y": y + 150}).json()
    assert st2["rows"] == st["rows"] + 1 and st2["ver"] > st["ver"]
    st3 = c.post(f"/app/api/{sid}/straighten/edit", json={"op": "del_row", "i": 2}).json(); assert st3["rows"] == st["rows"]
    for w in ("before", "after"):
        r = c.get(f"/app/api/{sid}/straighten/preview.png?which={w}&h=300")
        assert r.status_code == 200 and r.content[:4] == b"\x89PNG"
    _wait(c, c.post(f"/app/api/{sid}/straighten/apply"))
    st4 = c.get(f"/app/api/{sid}/straighten").json(); s = c.get(f"/app/api/{sid}/state").json()
    assert st4["applied"] and "nodes" not in st4 and s["straightened"]
    assert c.post(f"/app/api/{sid}/straighten/detect").status_code == 400          # edit first
    assert sm.data_summary(root)["straighten_pairs"] == 1                           # the pair was saved
    _wait(c, c.post(f"/app/api/{sid}/straighten/off", json={"keep": True}))
    st5 = c.get(f"/app/api/{sid}/straighten").json()
    assert st5["has"] and not st5["applied"] and st5["nodes"]
    assert c.post(f"/app/api/{sid}/straighten/off", json={}).json()["has"] is False


def test_app_tags_models_and_training_save(crooked_app):
    c, sid, root = crooked_app
    cid = c.get(f"/app/api/{sid}/curves").json()["curves"][0]["id"]
    assert c.post(f"/app/api/{sid}/curves/{cid}/tags", json={"line_style": "wavy"}).status_code == 400
    assert c.post(f"/app/api/{sid}/curves/{cid}/tags", json={"line_style": "dashed", "overlaps": ["zz"]}).json()["tags"] == \
        {"line_style": "dashed", "overlaps": []}
    m = c.get("/app/api/models").json()
    assert m["active"] == "base" and m["models"][0]["name"] == "base" and m["save_fixes"] is True
    assert c.post("/app/api/models/select", json={"name": "nope"}).status_code == 404
    _wait(c, c.post(f"/app/api/{sid}/section", json={"box": [100, 420], "rows": [0, 1600]}))
    _wait(c, c.post(f"/app/api/{sid}/depth", json={"mode": "labels", "labels": [[0, 1000], [1600, 1160]]}))
    cid = c.get(f"/app/api/{sid}/curves").json()["curves"][0]["id"]
    c.post(f"/app/api/{sid}/curves/{cid}/tags", json={"line_style": "dashed"})
    assert c.post(f"/app/api/{sid}/training/save", json={}).json()["saved"] == 0     # nothing fixed yet
    tr = [p for p in c.get(f"/core/api/sessions/{sid}/overlay").json()["trace"] if p[1] is not None]
    r0, x0 = tr[len(tr) // 3][:2]; r1 = tr[len(tr) // 3 + 20][0]
    c.app.state.editor.state.sessions[sid].s.add_stroke([(r0, x0), (r1, x0 + 4), (r0 + 5, x0 + 8), (r1 + 10, x0 + 8)])   # one guide stroke on the session
    out = c.post(f"/app/api/{sid}/training/save", json={}).json()
    assert out["saved"] == 1 and out["data"]["line_styles"] == {"dashed": 1}
    meta = json.loads((root / out["folders"][0] / "meta.json").read_text(encoding="utf-8"))
    assert meta["line_style"] == "dashed" and meta["model"] == "base" and meta["n_guides"] == 1
    c.post("/app/api/models/save_fixes", json={"on": False})
    assert c.post(f"/app/api/{sid}/training/save", json={}).json() == {"saved": 0, "off": True}
    assert c.post("/app/api/models/train", json={"name": "base"}).status_code == 400


def _bw_grid_panel(H=900, W=300, kick=True):
    """Straightened 1-bit track: grid every 40 px (cols) / 30 px (rows), 2 px wide, plus one curve
    (4 px) as wide as the grid lines, and optionally a gamma-ray kick filling half a row."""
    ink = np.zeros((H, W), bool)
    for x in range(20, W, 40):
        ink[:, x:x + 2] = True
    for y in range(15, H, 30):
        ink[y:y + 2] = True
    ys = np.arange(H); xc = (W / 2 + 70 * np.sin(ys / 90.0)).astype(int)
    curve = np.zeros_like(ink)
    for y, x in zip(ys, xc):
        curve[y, x - 2:x + 2] = True
    if kick:
        curve[453:457, xc[455]:xc[455] + W // 2] = True      # off the grid rows
    return ink | curve, curve, xc


def test_remove_straight_grid_keeps_curve():
    from pylogdigitizer.separation import remove_straight_grid
    ink, curve, _ = _bw_grid_panel()
    out = remove_straight_grid(ink)
    grid = ink & ~curve
    near = np.zeros_like(curve)
    near[:, 1:] |= curve[:, :-1]; near[:, :-1] |= curve[:, 1:]; near[1:] |= curve[:-1]; near[:-1] |= curve[1:]
    assert (out & grid & ~near).sum() < 0.02 * grid.sum()          # grid gone
    assert (out & curve).sum() > 0.9 * curve.sum()                   # curve kept, crossings too
    assert out[453:457].sum() > 0.8 * curve[453:457].sum()           # the kick is not taken for a grid row


def test_viewer_grid_removed_clears_depth_lines_inside_tracks():
    """The app viewer layer runs remove_straight_grid on each track panel (as the tracer
    already does), so depth lines inside the tracks go; ink between the tracks stays."""
    from pylogdigitizer.separation import remove_straight_grid_on_tracks
    H, gap, margin = 900, 80, 600
    left, curve_l, _ = _bw_grid_panel(H=H, W=300, kick=False)
    right, curve_r, _ = _bw_grid_panel(H=H, W=300, kick=False)
    mid = np.zeros((H, gap), bool)
    # depth lines also run across the gutter, as on a multi-track sheet
    for y in range(15, H, 30):
        mid[y:y + 2] = True
    pad = np.zeros((H, margin), bool)
    ink = np.concatenate([pad, left, mid, right, pad], axis=1)
    c0, c1 = margin, margin + 300
    c2, c3 = margin + 300 + gap, margin + 300 + gap + 300
    out = remove_straight_grid_on_tracks(ink, [(c0, c1), (c2, c3)])
    # inside each track: depth-line rows are cleared except at the curve
    for a, b, curve in ((c0, c1, curve_l), (c2, c3, curve_r)):
        panel, cleaned, cur = ink[:, a:b], out[:, a:b], curve
        grid = panel & ~cur
        near = np.zeros_like(cur)
        near[:, 1:] |= cur[:, :-1]; near[:, :-1] |= cur[:, 1:]
        near[1:] |= cur[:-1]; near[:-1] |= cur[1:]
        assert (cleaned & grid & ~near).sum() < 0.02 * grid.sum()
        assert (cleaned & cur).sum() > 0.9 * cur.sum()
    # gutter depth lines are outside the tracks and stay
    assert out[:, c1:c2].sum() > 0.9 * ink[:, c1:c2].sum()


def test_trace_straight_grid_follows_curve():
    from pylogdigitizer import curve_tracing as ct
    ink, _, xc = _bw_grid_panel(kick=False)
    T = ct.trace_track(ink, 0, px_per_ft=3.0, grid_removed="straight", min_area=0)
    err = np.abs(np.interp(np.arange(len(xc)), T["rows"], T["x"]) - xc)
    assert np.median(err) < 3 and np.mean(err < 6) > 0.9


def test_trace_prefer_style_mask():
    """A soft style preference picks the curve whose ink is in the mask, not the other one."""
    from pylogdigitizer import curve_tracing as ct
    H, W = 600, 200
    ink = np.zeros((H, W), bool); ys = np.arange(H)
    xa = (60 + 20 * np.sin(ys / 50.0)).astype(int); xb = (140 + 20 * np.cos(ys / 40.0)).astype(int)
    for y in ys:
        ink[y, xa[y] - 2:xa[y] + 2] = True; ink[y, xb[y] - 2:xb[y] + 2] = True
    want = np.zeros_like(ink)
    for y in ys:
        want[y, xb[y] - 3:xb[y] + 3] = True
    T = ct.trace_track(ink, 0, px_per_ft=3.0, min_area=0, prefer=want)
    x = np.interp(ys, T["rows"], T["x"])
    assert np.mean(np.abs(x - xb) < 5) > 0.9


def test_prefer_style_picks_the_dotted_curve():
    """prefer_style: the trace follows the curve drawn in that line style (dotted), not the solid one."""
    from pylogdigitizer import curve_tracing as ct
    H, W = 900, 300
    ink = np.zeros((H, W), bool); ys = np.arange(H)
    xa = (80 + 30 * np.sin(ys / 70.0)).astype(int); xb = (210 + 30 * np.cos(ys / 60.0)).astype(int)
    for y in ys:
        ink[y, xa[y] - 3:xa[y] + 3] = True                 # solid, thick
        if y % 12 < 8:
            ink[y, xb[y] - 2:xb[y] + 2] = True             # dashed, thin
    T = ct.trace_track(ink, 0, px_per_ft=3.0, min_area=0, grid_removed="straight", prefer_style="dotted thin")
    x = np.interp(ys, T["rows"], T["x"])
    assert np.mean(np.abs(x - xb) < 6) > 0.85


def _wrap_panel(H=900, W=300, side="right"):
    """A curve that runs past one track edge and comes back in at the other (drawn on the backup
    scale, as a wrap-around recorder does). Returns (ink, true continuous x)."""
    ys = np.arange(H); xt = 180 + 170 * np.sin(ys / 150.0)          # 10..350: past the right edge in places
    if side == "left":
        xt = W - xt
    ink = np.zeros((H, W), bool)
    for y, x in zip(ys, xt):
        for xp in range(int(round(x)) - 3, int(round(x)) + 3):     # 6 px stroke, cut by the edge
            ink[y, xp % W] = True
    return ink, xt


def test_trace_wrap_follows_curve_over_the_edge():
    from pylogdigitizer import curve_tracing as ct, workflows as wf
    for side in ("right", "left"):
        ink, xt = _wrap_panel(side=side)
        T = ct.trace_track(ink, 0, wrap=side)
        rows = T["rows"].astype(int); want = xt[rows]
        out = (want > 312) if side == "right" else (want < -12)
        inside = (want > 10) & (want < 290)
        assert out.any() and T["wrapped"][out].mean() > 0.9 and not T["wrapped"][inside].any()
        assert np.median(np.abs(T["x_unwrapped"] - want)) < 4                  # continuous position
        assert (T["x"] >= 0).all() and (T["x"] <= 300).all()                    # T["x"] stays on the paper
        v, wr = wf.trace_to_values(ink, T, 300, (0.0, 150.0), "linear", None, side, False)
        assert wr and np.median(np.abs(v - want * 0.5)) < 2                     # one track width (150) added / taken off
        T0 = ct.trace_track(ink, 0)                                             # without wrap: never past the scale
        v0, _ = wf.trace_to_values(ink, T0, 300, (0.0, 150.0), "linear", None, side, False)
        assert np.nanmax(v0) <= 150.5 and np.nanmin(v0) >= -0.5


def test_trace_wrap_follows_a_long_wrapped_stretch():
    """A curve that stays past the edge for a long stretch is still read as wrapped, not as a jump
    across the track to the low values."""
    from pylogdigitizer import curve_tracing as ct
    H, W = 1200, 300
    ys = np.arange(H)
    xt = np.where((ys > 350) & (ys < 750), 330, 270) + 15 * np.sin(ys / 40.0)
    xt = np.convolve(np.r_[[xt[0]] * 20, xt, [xt[-1]] * 20], np.ones(41) / 41, "valid")
    ink = np.zeros((H, W), bool)
    for y, x in zip(ys, xt):
        for xp in range(int(round(x)) - 3, int(round(x)) + 3):
            ink[y, xp % W] = True
    T = ct.trace_track(ink, 0, wrap="right")
    rows = T["rows"].astype(int)
    assert T["wrapped"][xt[rows] > 312].mean() > 0.9
    assert np.median(np.abs(T["x_unwrapped"] - xt[rows])) < 4


def test_trace_wrap_leaves_a_plain_curve_alone():
    from pylogdigitizer import curve_tracing as ct
    ink, curve, xc = _bw_grid_panel(kick=False)
    T = ct.trace_track(ink, 0, grid_removed="straight", wrap="right")
    assert not T["wrapped"].any()
    assert np.median(np.abs(T["x"] - xc[T["rows"].astype(int)])) < 4


# ---- depth map: misread labels keep their lattice value, missed labels are found, label-line offset
def test_trailing_misread_labels_keep_lattice_value():
    rows = [1000.0 + 300 * i for i in range(11)]
    vals = [2500, 2600, 2700, 2800, 2900, 110, 3280, 3080, 0, 3800, 600]     # 3000-3500 misread
    dm, anc, res, info = dc.calibrate_labels(rows, [], vals)
    assert info["n_lattice_filled"] >= 6 and abs(float(dm(rows[-1])) - 3500) < 0.5


def test_repeat_section_restart_stops_the_lattice():
    rows = [1000.0 + 300 * i for i in range(9)]
    vals = [2500, 2600, 2700, 2800, 2900, 3000, 2500, 2600, 2700]      # numbering starts over
    dm, anc, res, info = dc.calibrate_labels(rows, [], vals)
    assert max(d for _, d in anc) == 3000


def test_label_offset_from_heavy_line():
    heavy = np.arange(900.0, 4000, 150)                 # 50-ft heavy lines, labels printed 22 px below
    rows = [900.0 + 22 + 300 * i for i in range(8)]
    dm, anc, res, info = dc.calibrate_labels(rows, heavy, [1000 + 100 * i for i in range(8)])
    assert info["label_line_offset_px"] == 22 and abs(float(dm(900.0 + 300 * 3)) - 1300) < 0.2


def test_extend_labels_finds_missed_labels():
    ink = np.zeros((3000, 70), bool)
    for r in range(300, 2800, 300):            # one 3-digit label every 300 px
        for j in range(3):
            ink[r - 8:r + 8, 22 + 7 * j:27 + 7 * j] = True
    labs = [l for l in dc.find_label_blobs(ink[:, 5:-5]) if l["row"] > 1600]
    assert len(labs) == 4
    out = dc.extend_labels(ink, labs, row_min=100)
    assert [round(l["row"] / 300) for l in out] == list(range(1, 10))


def test_even_rows_map_spaces_depth_lines_evenly():
    H, W = 3000, 400
    ink = np.zeros((H, W), bool)
    rows = 200 + np.cumsum(np.r_[0, np.where(np.arange(70) < 35, 30.0, 32.0)])   # stretched lower half
    for r in rows:
        ink[int(r), 20:380] = True
    ink[:, 20] = ink[:, 379] = True                                              # track edges
    m, info = sg.even_rows_map(ink)
    assert m is not None and len(info["runs"]) == 1
    assert info["max_move_px"] > 0 and info["runs"][0]["lines"]
    assert {k for k in info["runs"][0]["lines"][0]} >= {"src", "dst", "move_px"}
    out = sg.apply_rows(ink, m)
    ev = sg.preview_evened(out, info, height=400)
    assert ev.shape[0] == 400 and ev.ndim == 3
    marked = (np.abs(ev.astype(int) - ev.mean(-1, keepdims=True).astype(int)).max(-1) > 25)
    assert 0 < marked.mean() < 0.12
    if ev.shape[1] > 40:
        assert marked[:, 30:].mean() < 0.05
    assert len(set(ev.mean(-1).astype("uint8").ravel())) > 3
    box = sg.log_window(out.shape[0], out.shape[1], even_info=info, ink=out)
    assert 0 <= box[0] < box[1] <= out.shape[0] and box[1] - box[0] < out.shape[0]
    p = out[:, 100:300].sum(1); got = np.flatnonzero(p > 100)
    g = np.diff(got)
    assert g.max() - g.min() <= 1 and out[:, 20].all() and out[:, 379].all()


def test_log_window_stays_in_log_body():
    """The zoom window stays inside the log interval and does not expand into a
    header above it, even when the target height is taller than the log."""
    H, W = 4000, 500
    short = (1500, 2800)                       # 1300 px body, target 700 ft * 3 = 2100 px
    box = sg.log_window(H, W, px_per_ft=3.0, section_rows=short, target_ft=700)
    assert box[0] >= 1500 and box[1] <= 2800
    assert box[1] - box[0] >= 80
    long = (200, 3800)
    box2 = sg.log_window(H, W, px_per_ft=3.0, section_rows=long, target_ft=700)
    assert box2[0] >= 200 and box2[1] <= 3800
    assert abs((box2[1] - box2[0]) - 2100) <= 2
    assert box2[1] >= 3790                     # lower end of the body
    # A short working interval on a longer depth-line run: grow to ~target_ft,
    # keep the interval in view, and stay out of the header above the first line.
    lines = [{"dst": y, "src": y, "move_px": 0} for y in range(400, 3600, 30)]
    info = {"runs": [{"n": len(lines), "lines": lines, "spacing": 30, "row0": 400, "row1": 3600}]}
    box3 = sg.log_window(H, W, even_info=info, px_per_ft=3.0, section_rows=(3000, 3500), target_ft=700)
    assert box3[0] >= 400 and box3[1] <= 3600
    assert box3[1] >= 3490
    assert abs((box3[1] - box3[0]) - 2100) <= 2
    assert 3000 >= box3[0] and 3500 <= box3[1]
    # A clearly larger evened move away from the working interval: zoom there.
    lines = [{"dst": y, "src": y, "move_px": (20.0 if 1100 <= y <= 1300 else 0.0)}
             for y in range(400, 3600, 30)]
    info = {"runs": [{"n": len(lines), "lines": lines, "spacing": 30, "row0": 400, "row1": 3600,
                      "max_move_px": 20.0}]}
    box4 = sg.log_window(H, W, even_info=info, px_per_ft=3.0, section_rows=(3000, 3500), target_ft=700)
    assert box4[0] >= 400 and box4[1] <= 3600
    assert box4[0] <= 1100 and box4[1] >= 1300          # contains the 20 px bump
    assert box4[1] - box4[0] == box3[1] - box3[0] or abs((box4[1] - box4[0]) - 2100) <= 40


# ---- round 5 / multi-curve: curves of one track traced separately and checked against each other
def test_trace_separately_keeps_two_curves_apart():
    """A thin dotted curve with a gap next to a thick solid one: traced alone it rides the solid
    curve's ink in the gap; after the cross-check the solid keeps its trace and the dotted one
    leaves that ink or is flagged for review there."""
    from pylogdigitizer import curve_tracing as ct, workflows as wf

    class S:
        def __init__(self, pan, style):
            self.pan, self.section, self.T, self.dm = pan, {"rows": (0, len(pan))}, None, None
            self.trace_kw = dict(min_area=0, grid_removed="straight", prefer_style=style)

        def auto_trace(self):
            self.T = ct.trace_track(self.pan, 0, px_per_ft=3.0, **self.trace_kw)

        def _update_values(self):
            pass

    H, W = 900, 300
    ink = np.zeros((H, W), bool); ys = np.arange(H)
    xa = (110 + 50 * np.sin(ys / 80.0)).astype(int); xb = (150 + 40 * np.cos(ys / 70.0)).astype(int)
    for y in ys:
        ink[y, xa[y] - 3:xa[y] + 3] = True
        if y % 12 < 8 and not 400 <= y < 520:
            ink[y, xb[y] - 2:xb[y] + 2] = True
    a, b = S(ink, "solid thick"), S(ink, "dotted thin")
    ca, cb = dict(name="A", s=a, review=[]), dict(name="B", s=b, review=[])
    wf.trace_separately([cb, ca])
    xs = lambda s: np.interp(ys, s.T["rows"], s.T["x"])
    assert np.mean(np.abs(xs(a) - xa) < 6) > 0.95                 # the solid curve keeps its own line
    on_b = np.abs(xs(b) - xb) < 6
    nul_b = np.asarray(b.T.get("null"), bool)
    # only the drawn dotted ink (8 on / 4 off); dash gaps stay null and are not interpolated
    drawn = ((ys % 12) < 8) & ((ys < 380) | (ys >= 540))
    assert on_b[drawn].mean() > 0.9                               # the dotted one on its line where drawn
    # in the long undrawn gap the dotted trace must leave the solid (null, or not on A's x)
    shared = np.mean((np.abs(xs(a) - xs(b))[400:520] < 3) & ~nul_b[400:520])
    assert shared < 0.5 or any("shares ink with A" in r for r in cb["review"])


def test_trace_by_lines_picks_lines_and_style_vote():
    """Two curves named in the header, three style classes found: two lines are traced, each curve
    takes the line matching its style, the lines do not cross, the extra class is left out."""
    from pylogdigitizer import curve_tracing as ct, workflows as wf

    class S:
        def __init__(self, pan, style):
            self.pan, self.section, self.T, self.dm = pan, {"rows": (0, len(pan))}, None, None
            self.trace_kw = dict(min_area=0, grid_removed="straight", prefer_style=style)

        def auto_trace(self):
            self.T = ct.trace_track(self.pan, 0, px_per_ft=3.0, **self.trace_kw)

        def _update_values(self):
            pass

    H, W = 900, 300
    ink = np.zeros((H, W), bool); ys = np.arange(H)
    xa = (80 + 40 * np.sin(ys / 80.0)).astype(int); xb = (210 + 40 * np.cos(ys / 70.0)).astype(int)
    for y in ys:
        ink[y, xa[y] - 3:xa[y] + 3] = True
        if y % 12 < 8:
            ink[y, xb[y] - 1:xb[y] + 1] = True
    cs = [dict(name=n, cls=st, header=h, s=S(ink, st), review=[]) for n, st, h in
          (("RES", "dotted thin", "RES"), ("COND", "solid thick", "COND"), ("X", "dashed thick", ""))]
    notes = wf.trace_by_lines(cs)
    xs = lambda s: np.interp(ys, s.T["rows"], s.T["x"])
    cond, res = cs[1]["s"], cs[0]["s"]
    assert np.mean(np.abs(xs(cond) - xa) < 6) > 0.9 and np.mean(np.abs(xs(res) - xb) < 6) > 0.9
    assert (xs(cond) < xs(res)).all() and cs[2].get("drop") and notes


def test_scale_line_constraints_pin_zero_at_edge():
    """A unique 0-at-the-right (or left) scale pins that curve to the edge line; shared or
    missing ends do not override the style vote."""
    from pylogdigitizer.workflows import _scale_line_constraints
    cond = dict(name="COND", left=2000, right=0)
    res = dict(name="RES", left=0, right=1)
    open_ = dict(name="RES")                    # no finite ends
    same_a = dict(name="A", left=0, right=100)
    same_b = dict(name="B", left=0, right=100)
    both0 = dict(name="C", left=2000, right=0)
    assert _scale_line_constraints([cond, res], 2) == {0: 1, 1: 0}
    assert _scale_line_constraints([cond, open_], 2) == {0: 1}
    assert _scale_line_constraints([same_a, same_b], 2) == {}
    assert _scale_line_constraints([cond, both0], 2) == {}
    assert _scale_line_constraints([dict(name="GR", left=0, right=120)], 1) == {}
    # ends can come from the session scale when the dict itself has none
    class S:
        scale = dict(left=2000, right=0)
    assert _scale_line_constraints([dict(name="COND", s=S()), dict(name="RES")], 2) == {0: 1}


def test_trace_by_lines_zero_at_edge_overrides_style_vote():
    """Two curves share a track: style vote would put the solid (left) line on COND, but
    COND's scale is 2000–0 (0 at the right) and RES is 0–1, so COND takes the right line."""
    from pylogdigitizer import curve_tracing as ct, workflows as wf

    class S:
        def __init__(self, pan, style):
            self.pan, self.section, self.T, self.dm = pan, {"rows": (0, len(pan))}, None, None
            self.trace_kw = dict(min_area=0, grid_removed="straight", prefer_style=style)
            self.scale = {}

        def auto_trace(self):
            self.T = ct.trace_track(self.pan, 0, px_per_ft=3.0, **self.trace_kw)

        def _update_values(self):
            pass

    H, W = 900, 300
    ink = np.zeros((H, W), bool); ys = np.arange(H)
    xa = (80 + 40 * np.sin(ys / 80.0)).astype(int); xb = (210 + 40 * np.cos(ys / 70.0)).astype(int)
    for y in ys:
        ink[y, xa[y] - 3:xa[y] + 3] = True
        if y % 12 < 8:
            ink[y, xb[y] - 1:xb[y] + 1] = True
    cs = [dict(name=n, cls=st, header=h, left=l, right=r, s=S(ink, st), review=[]) for n, st, h, l, r in
          (("RES", "dotted thin", "RES", 0, 1), ("COND", "solid thick", "COND", 2000, 0))]
    notes = wf.trace_by_lines(cs)
    xs = lambda s: np.interp(ys, s.T["rows"], s.T["x"])
    cond, res = cs[1]["s"], cs[0]["s"]
    # COND must sit on the right line (xb) despite being labelled solid thick (the left ink)
    assert np.mean(np.abs(xs(cond) - xb) < 6) > 0.9 and np.mean(np.abs(xs(res) - xa) < 6) > 0.9
    assert (xs(res) < xs(cond)).all()


def test_spike_tip_insertion_removed():
    """Spike-tip and gap-spike insertion is gone: no sample is moved to a far sideways tip
    (those tips were made-up peaks and sometimes landed off this curve's ink)."""
    import inspect
    from pylogdigitizer import workflows as wf
    assert not hasattr(wf, "_spike_tips")
    assert not hasattr(wf, "_gap_spikes")
    assert not hasattr(wf, "_filter_tips")
    assert "use_tips" not in inspect.signature(wf.trace_by_lines).parameters



def test_scale_frac_from_points_needs_both_ends():
    """A column window is derived only when printed numbers (or a terminal tick) mark both
    ends of a span clearly narrower than the track; mid-only or full-track readings stay None."""
    from pylogdigitizer.header_ocr import scale_frac_from_points
    grid = [i / 10 for i in range(11)]
    assert scale_frac_from_points([(0.3, 25), (0.4, 50)], grid) is None
    assert scale_frac_from_points([(0.0, 0), (1.0, 100)], grid) is None
    assert scale_frac_from_points([(0.5, 10)], grid) is None
    fr = scale_frac_from_points([(0.0, 0), (0.2, 2), (0.5, 20)], grid, end_tick=0.5)
    assert fr is not None and abs(fr[0] - 0.0) <= 0.02 and abs(fr[1] - 0.5) <= 0.02
    # terminal tick past the last mid number, with a number at the left end
    fr = scale_frac_from_points([(0.02, 0), (0.2, 2), (0.35, 5)], grid, end_tick=0.5)
    assert fr is not None and abs(fr[1] - 0.5) <= 0.02


def test_trace_by_lines_respects_scale_frac_window():
    """A confirmed column window is a search bound: that curve stays inside it (plus a small
    overshoot); a neighbour without a window can still use the rest of the track."""
    from pylogdigitizer import curve_tracing as ct, workflows as wf

    class S:
        def __init__(self, pan, style):
            self.pan, self.section, self.T, self.dm = pan, {"rows": (0, len(pan))}, None, None
            self.trace_kw = dict(min_area=0, grid_removed="straight", prefer_style=style)
            self.scale = {}

        def auto_trace(self):
            self.T = ct.trace_track(self.pan, 0, px_per_ft=3.0, **self.trace_kw)

        def _update_values(self):
            pass

    H, W = 900, 300
    ink = np.zeros((H, W), bool); ys = np.arange(H)
    xa = (80 + 40 * np.sin(ys / 80.0)).astype(int); xb = (210 + 40 * np.cos(ys / 70.0)).astype(int)
    for y in ys:
        ink[y, xa[y] - 3:xa[y] + 3] = True
        if y % 12 < 8:
            ink[y, xb[y] - 1:xb[y] + 1] = True
    cs = [dict(name=n, cls=st, header=h, left=l, right=r, scale_frac=fr, s=S(ink, st), review=[])
          for n, st, h, l, r, fr in
          (("RES", "dotted thin", "RES", 0, 1, [0.0, 0.5]),
           ("COND", "solid thick", "COND", 2000, 0, None))]
    wf.trace_by_lines(cs)
    res, cond = cs[0]["s"], cs[1]["s"]
    xr = np.interp(ys, res.T["rows"], res.T["x"])
    xc = np.interp(ys, cond.T["rows"], cond.T["x"])
    lo, hi = wf._frac_bounds(W, [0.0, 0.5], overshoot=0.03)
    assert np.nanmax(xr) <= hi + 1.0 and np.nanmin(xr) >= lo - 1.0
    assert np.mean(np.abs(xc - xb) < 6) > 0.9




def test_curve_objects_join_short_gaps_and_split_by_style():
    """Short vertical gaps in one style join into one object; a second style stays separate."""
    from pylogdigitizer.workflows import _curve_object_labels
    H, W = 80, 60
    ink = np.zeros((H, W), bool)
    ink[5:30, 10:14] = True
    ink[40:70, 10:14] = True          # 10-row gap, joins at join_px=21
    ink[5:70, 40:44] = True           # a second stroke
    solid = ink.copy(); solid[:, 40:] = False
    dotted = ink.copy(); dotted[:, :20] = False
    lab = _curve_object_labels(ink, join_px=21, style_masks=[solid, dotted])
    # the gapped left stroke is one object
    assert lab[10, 12] > 0 and lab[10, 12] == lab[50, 12]
    # the right stroke is a different object (different style mask)
    assert lab[10, 42] > 0 and lab[10, 42] != lab[10, 12]
    # without a large enough join, the gap stays two objects
    lab2 = _curve_object_labels(solid, join_px=3)
    assert lab2[10, 12] > 0 and lab2[10, 12] != lab2[50, 12]


def test_object_guide_off_by_default_and_does_not_break_assignment():
    """The object guide is off by default; turning it on is a soft preference and still
    assigns the 0-at-the-edge line correctly."""
    import inspect
    from pylogdigitizer import curve_tracing as ct, workflows as wf
    assert inspect.signature(wf.trace_by_lines).parameters["object_guide"].default is False

    class S:
        def __init__(self, pan, style):
            self.pan, self.section, self.T, self.dm = pan, {"rows": (0, len(pan))}, None, None
            self.trace_kw = dict(min_area=0, grid_removed="straight", prefer_style=style)
            self.scale = {}

        def auto_trace(self):
            self.T = ct.trace_track(self.pan, 0, px_per_ft=3.0, **self.trace_kw)

        def _update_values(self):
            pass

    H, W = 900, 300
    ink = np.zeros((H, W), bool); ys = np.arange(H)
    xa = (80 + 40 * np.sin(ys / 80.0)).astype(int); xb = (210 + 40 * np.cos(ys / 70.0)).astype(int)
    for y in ys:
        ink[y, xa[y] - 3:xa[y] + 3] = True
        if y % 12 < 8:
            ink[y, xb[y] - 1:xb[y] + 1] = True
    cs = [dict(name=n, cls=st, header=h, left=l, right=r, s=S(ink, st), review=[]) for n, st, h, l, r in
          (("RES", "dotted thin", "RES", 0, 1), ("COND", "solid thick", "COND", 2000, 0))]
    wf.trace_by_lines(cs, object_guide=True)
    xs = lambda s: np.interp(ys, s.T["rows"], s.T["x"])
    cond, res = cs[1]["s"], cs[0]["s"]
    assert np.mean(np.abs(xs(cond) - xb) < 6) > 0.9 and np.mean(np.abs(xs(res) - xa) < 6) > 0.9



def test_wrapped_blob_beside_border_survives_grid_removal():
    """A curve that wraps at the track edge makes a big blob next to the border line; grid removal
    must keep it (it has plenty of ink off the lines), not drop it with the line pieces."""
    from pylogdigitizer.separation import remove_straight_grid
    H, W = 300, 200
    ink = np.zeros((H, W), bool)
    ink[:, 0:5] = True; ink[:, 60:66] = True; ink[:, 120:126] = True; ink[:, 195:200] = True
    for y in range(0, H, 50):
        ink[y:y + 3] = True
    ink[110:140, 8:50] = True                                    # the blob
    out = remove_straight_grid(ink)
    assert out[120:130, 12:45].mean() > 0.8


def test_remove_straight_grid_follows_sheared_columns():
    """A straightened panel can still have grid columns that walk a few px down the hole.
    Windowed column detection should erase them in the lower half too, while keeping a curve."""
    from pylogdigitizer.separation import remove_straight_grid
    H, W = 1200, 400
    ink = np.zeros((H, W), bool)
    ys = np.arange(H)
    # 8 grid columns, shear 8 px over the panel, 3 px wide, plus depth lines
    for k in range(8):
        x0 = 30 + 45 * k
        xs = (x0 + 8 * ys / H).astype(int)
        for y, x in zip(ys, xs):
            ink[y, x:x + 3] = True
    for y in range(20, H, 50):
        ink[y:y + 2] = True
    # a wiggly curve, not on a grid column
    xc = (200 + 40 * np.sin(ys / 70.0)).astype(int)
    curve = np.zeros_like(ink)
    for y, x in zip(ys, xc):
        curve[y, max(0, x - 2):x + 3] = True
    ink |= curve
    out = remove_straight_grid(ink)
    lo, hi = 800, 1100
    grid = ink & ~curve
    near = np.zeros_like(curve)
    near[:, 1:] |= curve[:, :-1]; near[:, :-1] |= curve[:, 1:]
    near[1:] |= curve[:-1]; near[:-1] |= curve[1:]
    leftover = (out[lo:hi] & grid[lo:hi] & ~near[lo:hi]).mean()
    assert leftover < 0.05, leftover
    assert (out[lo:hi] & curve[lo:hi]).sum() > 0.85 * curve[lo:hi].sum()


def test_paper_jump_keeps_trace_on_its_line():
    """A gap in one line next to another line: without the paper term the path hops over the paper
    to the other line; with it the path stays and crosses the gap, in every backend."""
    from pylogdigitizer import curve_tracing as ct
    H, W = 120, 60
    cost = np.ones((H, W)); cost[:, 10] = 0.0; cost[40:80, 10] = 1.0; cost[30:90, 45] = 0.0
    kw = dict(max_step=30, smooth=0.02, seg_weight=3.0)
    p0 = ct.trace(cost, use="python", **kw)
    p1 = ct.trace(cost, use="python", paper_jump=1.0, paper_free=2, **kw)
    assert (p0 == 45).any() and (p1 == 10).all()
    if ct.HAVE_RUST:
        assert np.array_equal(ct.trace(cost, use="rust", paper_jump=1.0, paper_free=2, **kw), p1)
        assert (ct.trace(cost, use="rust", **kw) == 45).any()      # hops too (ties may differ in row)
    if ct.HAVE_NUMBA:
        assert np.array_equal(ct.trace(cost, use="numba", paper_jump=1.0, paper_free=2, **kw), p1)


def test_trace_separately_swaps_back_shares_and_flags():
    """Cross-check of separate traces (stand-in traces): a stretch where two curves changed sides
    without meeting is switched back; a long shared stretch goes to the curve whose line style
    matches the whole line and the other one is traced again off it; a curve that only rides the
    others' lines is left out (drop note)."""
    from pylogdigitizer import curve_tracing as ct, workflows as wf
    n, W = 300, 100

    class S:
        def __init__(self, make):
            self.pan, self.section, self.dm, self.T = np.zeros((n, W), bool), {"rows": (0, n)}, None, None
            self.pan[:, 18:23] = True; self.pan[:, 68:73] = True      # the two lines' ink
            self.trace_kw, self.make = {}, make

        def auto_trace(self):
            x = self.make(self.trace_kw).astype(float)
            self.T = dict(x=x, rows=np.arange(n) + 0.5, row0=0, fy=1, path=(x // 2).astype(int),
                          off_left=np.zeros(n, bool), off_right=np.zeros(n, bool), traced_panel=self.pan)

        def _update_values(self):
            pass

    def make_a(kw):
        x = np.full(n, 20); x[100:150] = 70
        return x

    def make_b(kw):
        x = np.full(n, 70)
        if not kw.get("avoid_paths"):
            x[100:150] = 20; x[200:240] = 20        # swapped, then on A's line
        return x

    make_c = lambda kw: np.where(np.arange(n) < 200, 20, 70)
    masks = {"solid": (15, 26), "dashed": (65, 76), "dotted": (0, 0)}

    def fake_mask(clean, style):
        m = np.zeros(clean.shape, bool); a, b = masks[style]; m[:, a:b] = True
        return m

    orig = ct._style_mask; ct._style_mask = fake_mask
    try:
        A, B, C = (dict(name=k, s=S(f), review=[]) for k, f in (("A", make_a), ("B", make_b), ("C", make_c)))
        for c, st in ((A, "solid"), (B, "dashed"), (C, "dotted")):
            c["s"].trace_kw["prefer_style"] = st
        notes = wf.trace_separately([A, B, C])
    finally:
        ct._style_mask = orig
    xa, xb = A["s"].T["x"], B["s"].T["x"]
    assert (xa == 20).all() and (xb == 70).all()
    assert any("A / B: lines swapped back at 100-149 ft" in t for t in notes)
    assert any("B moved off A's line" in t for t in notes)
    assert C.get("drop") and "left out" in C["drop"] and "100%" in C["drop"]
    assert not A.get("drop") and not B.get("drop")


def test_refine_trace_tip_null_and_one_px():
    """Last pass of a straightened trace: x at the 1-px ink middle, the far end at a flat turn (tip),
    a cut across paper put back on the same stroke, and a long stretch without curve set null."""
    from pylogdigitizer import curve_tracing as ct
    H, W = 400, 200
    clean = np.zeros((H, W), bool)
    for y in range(200):
        clean[y, 100:107] = True                    # a straight stroke, 7 px wide (middle 103.5)
    clean[100, 60:107] = True                        # a flat turn to the left at row 100: tip at 60
    T = dict(rows=np.arange(H) + 0.5, x=np.full(H, 120.0), row0=0, fy=1,
             off_left=np.zeros(H, bool), off_right=np.zeros(H, bool))
    T["x"][:200] = 103.0; T["x"][50] = 112.0          # one row cut across paper, 9 px off the stroke
    R = ct.refine_trace(T, clean, px_per_ft=3.0)
    assert abs(R["x"][10] - 103.5) < 0.01             # 1-px middle, not a 2-px cell
    assert abs(R["x"][50] - 103.5) < 0.01             # back on the stroke
    assert R["x"][100] < 70                           # the tip, not the middle (~83) of the flat run
    assert not R["null"][:150].any() and R["null"][300:].all()   # rows 200+: no curve -> null


def test_follow_ink_thick_spike_reads_tip_at_its_centre_row():
    """A seven-row-thick flat spike is one pen stroke: the path runs out to the tip and back
    along its centreline, so the spike's centre row reads the tip; every row stays on ink.
    Where the guide already sits mid-stroke the result is the same."""
    from pylogdigitizer import curve_tracing as ct
    H, W = 80, 200
    clean = np.zeros((H, W), bool)
    for y in range(H):
        clean[y, 100:107] = True
    for y in range(30, 37):
        clean[y, 50:107] = True                      # seven-row spike to the left; tip at 50
    T = dict(rows=np.arange(H) + 0.5, x=np.full(H, 103.5), row0=0, fy=1,
             off_left=np.zeros(H, bool), off_right=np.zeros(H, bool))
    T2 = dict(T, x=np.full(H, 103.5)); T2["x"][30:37] = 78.5
    for R in (ct.refine_trace(T, clean), ct.refine_trace(T2, clean)):
        assert R["x"][33] < 60, R["x"][33]           # the tip, not the middle (~78) of the run
        ok = ~R["null"]
        assert all(clean[k, int(R["x"][k])] for k in np.flatnonzero(ok))
        xs = np.concatenate([p["x"] for p in R["ink_path"]])
        assert xs.min() < 56                          # the drawn path reaches the tip


def test_refine_trace_wide_run_merged_only_with_neighbour():
    """A run wider than 0.35 of the track is a tip of this curve unless a neighbour's x sits on
    it; with no neighbour list the old cap is kept, so a merged stroke is not hopped."""
    from pylogdigitizer import curve_tracing as ct
    H, W = 40, 200
    clean = np.zeros((H, W), bool)
    for y in range(H):
        clean[y, 20:28] = True
    clean[20, 20:181] = True                         # 161 px = 0.8 of the track
    def T0():
        return dict(rows=np.arange(H) + 0.5, x=np.full(H, 24.0), row0=0, fy=1,
                    off_left=np.zeros(H, bool), off_right=np.zeros(H, bool))
    R0 = ct.refine_trace(T0(), clean)                # no neighbour list: keep the DP x
    assert abs(R0["x"][20] - 24) < 2
    R1 = ct.refine_trace(T0(), clean, neighbour_x=[np.full(H, 190.0)])
    assert R1["x"][20] > 160                         # neighbour off the run: snap to the far end
    R2 = ct.refine_trace(T0(), clean, neighbour_x=[np.full(H, 100.0)])
    assert abs(R2["x"][20] - 24) < 2                 # neighbour on the run: do not hop


def test_refine_trace_depth_line_keeps_body_connected_ink_only():
    """A spike along a ruled depth line is put back only for the piece connected to this curve's
    body; the rest of the line, and a second blob on the same line, stay out."""
    from pylogdigitizer import curve_tracing as ct
    H, W = 80, 200
    raw = np.zeros((H, W), bool)
    raw[40:43] = True                                # 3 px depth line, full width
    for y in range(H):
        raw[y, 37:44] = True                         # body at x ~40
    raw[39:44, 37:101] = True                        # spike along the line, thicker, tip at 100
    raw[40:43, 160:185] = True                       # another curve's blob on the same line
    clean = raw.copy()
    clean[40:43] = False                             # as if the ruled line was erased
    for y in range(H):                               # body survives off the line
        if y < 39 or y > 43:
            clean[y, 37:44] = True
    T = dict(rows=np.arange(H) + 0.5, x=np.full(H, 40.5), row0=0, fy=1,
             off_left=np.zeros(H, bool), off_right=np.zeros(H, bool))
    R = ct.refine_trace(T, clean, raw=raw, neighbour_x=[])
    # depth-line rows go out to the spike tip, not to the right edge or the other blob
    assert 85 < R["x"][41] < 120, R["x"][41]
    # without raw, the ruled-line ink is gone and the sample stays on the body
    R0 = ct.refine_trace(T, clean, neighbour_x=[])
    assert abs(R0["x"][41] - 40.5) < 8
    # the other blob on the same line, even if a neighbour sits there, is not this curve's ink
    neigh = [np.full(H, 172.0)]
    Rn = ct.refine_trace(dict(T, x=T["x"].copy()), clean, raw=raw, neighbour_x=neigh)
    assert 85 < Rn["x"][41] < 120, Rn["x"][41]



def test_follow_ink_flat_turn_out_and_back_on_one_row():
    """A flat turn on one pixel row is one stroke out to the tip and back: the path keeps it as
    drawn, and samples on that row read the path where the pen is at their depth (on ink)."""
    from pylogdigitizer import curve_tracing as ct
    H, W = 40, 200
    clean = np.zeros((H, W), bool)
    for y in range(H):
        clean[y, 100:107] = True
    clean[20, 40:107] = True                         # flat turn to the left; tip at 40
    T = dict(rows=np.arange(H) + 0.5, x=np.full(H, 103.5), row0=0, fy=1,
             off_left=np.zeros(H, bool), off_right=np.zeros(H, bool))
    R = ct.refine_trace(T, clean)
    assert R["x"][20] < 50                           # the row's centre: the pen is at the tip
    assert all(clean[k, int(R["x"][k])] for k in np.flatnonzero(~R["null"]))
    P = R["ink_path"][0]
    on20 = P["x"][P["r"] == 20]
    assert on20.min() < 45 and on20[-1] > 95         # out to the tip, then back to the body


def test_follow_ink_out_and_back_reaches_arm_via_adjacent_rows():
    """A peak row has a left stub and a long right arm with paper between them on that row.
    The arm is reached along ink through the row above (never across paper on one row), and
    the path goes out to its far end. Without the bridge the isolated arm is not this curve's
    ink and is never visited (no invented point)."""
    from pylogdigitizer import curve_tracing as ct
    H, W = 40, 400
    clean = np.zeros((H, W), bool)
    for y in range(H):
        clean[y, 37:44] = True                       # body
    clean[19, 37:151] = True                         # row above bridges body to the arm
    clean[20, 80:151] = True                         # arm on the peak row, gap 44-80
    T = dict(rows=np.arange(H) + 0.5, x=np.full(H, 40.5), row0=0, fy=1,
             off_left=np.zeros(H, bool), off_right=np.zeros(H, bool))
    R = ct.refine_trace(T, clean)
    xs = np.concatenate([p["x"] for p in R["ink_path"]])
    assert xs.max() > 140                            # far end of the arm
    assert all(clean[k, int(R["x"][k])] for k in np.flatnonzero(~R["null"]))
    clean[19, 44:151] = False                        # no bridge
    R0 = ct.refine_trace(T, clean)
    xs0 = np.concatenate([p["x"] for p in R0["ink_path"]])
    assert xs0.max() < 50


def test_refine_trace_seed_off_ink_reads_the_path():
    """A guide sample on blank paper does not decide the value: the path along the stroke
    passes that row, so the row reads the stroke (on ink), not the paper."""
    from pylogdigitizer import curve_tracing as ct
    H, W = 30, 80
    clean = np.zeros((H, W), bool)
    for y in range(H):
        clean[y, 20:26] = True
    T = dict(rows=np.arange(H) + 0.5, x=np.full(H, 23.0), row0=0, fy=1,
             off_left=np.zeros(H, bool), off_right=np.zeros(H, bool))
    T["x"][10] = 60.0                                # paper, far from the stroke
    R = ct.refine_trace(T, clean)
    assert not R["null"][10] and 20 <= R["x"][10] <= 26


def test_follow_ink_breaks_where_ink_does_not_connect():
    """Two strokes with paper between them are two path pieces: nothing is drawn across the
    paper, the row where the second piece starts is null, and rows past the ink are null."""
    from pylogdigitizer import curve_tracing as ct
    H, W = 40, 80
    clean = np.zeros((H, W), bool)
    clean[0:20, 10:16] = True
    clean[20:34, 40:46] = True
    T = dict(rows=np.arange(H) + 0.5, x=np.where(np.arange(H) < 20, 13.0, 43.0), row0=0, fy=1,
             off_left=np.zeros(H, bool), off_right=np.zeros(H, bool))
    R = ct.refine_trace(T, clean)
    assert len(R["ink_path"]) == 2
    for P in R["ink_path"]:
        assert np.all(np.abs(np.diff(P["x"])) <= 1) or P["x"].max() - P["x"].min() < 7
    assert R["null"][20] and not R["null"][19] and not R["null"][25]
    assert R["null"][36:].all()


def test_follow_ink_object_preference_is_soft_and_optional():
    """Past the last guide a thick stroke forks into itself and a glued thin line that both carry
    on down. Without the object preference the way is not clear and the path stops; with it the
    path stays in the thick stroke's ink object. Nothing is forced: a fork with no branch in the
    current object still follows the normal rules."""
    from pylogdigitizer import curve_tracing as ct
    H, W = 90, 120
    clean = np.zeros((H, W), bool)
    clean[0:80, 20:27] = True                        # thick stroke
    for y in range(30, 80):
        clean[y, 27 + (y - 30):30 + (y - 30)] = True  # thin line glued at row 30
    T = dict(rows=np.arange(H) + 0.5, x=np.full(H, 23.5), row0=0, fy=1,
             off_left=np.zeros(H, bool), off_right=np.zeros(H, bool))
    T["x"][26:] = np.nan                             # no guide past row 25
    R0 = ct.follow_ink(dict(T), clean, 3.0, objects=False)
    R1 = ct.follow_ink(dict(T), clean, 3.0, objects=True)
    assert R0["null"][40:76].all()
    assert not R1["null"][40:76].any() and np.allclose(R1["x"][40:76], 23.5, atol=1.5)


def test_follow_ink_style_preference_is_soft():
    """Style scores on ink objects are a soft fork cue: a clear margin keeps the path on the
    preferred style; a missing or weak map does not force a stop or exclude ink."""
    from pylogdigitizer import curve_tracing as ct
    H, W = 90, 120
    clean = np.zeros((H, W), bool)
    clean[0:80, 20:27] = True
    for y in range(30, 80):
        clean[y, 27 + (y - 30):30 + (y - 30)] = True
    T = dict(rows=np.arange(H) + 0.5, x=np.full(H, 23.5), row0=0, fy=1,
             off_left=np.zeros(H, bool), off_right=np.zeros(H, bool))
    T["x"][26:] = np.nan
    style_p = np.zeros((H, W), np.float32)
    style_p[0:80, 20:27] = 1.0
    for y in range(30, 80):
        style_p[y, 27 + (y - 30):30 + (y - 30)] = 0.1
    R0 = ct.follow_ink(dict(T), clean, 3.0, objects=False, style=False)
    # style scores plus object preference (explicit) stay on the preferred stroke
    R1 = ct.follow_ink(dict(T), clean, 3.0, objects=True, style=True, style_p=style_p)
    assert R0["null"][40:76].all()
    assert not R1["null"][40:76].any() and np.allclose(R1["x"][40:76], 23.5, atol=1.5)
    # weak / flat scores do not invent a hard stop
    flat = np.full((H, W), 0.5, np.float32)
    Rw = ct.follow_ink(dict(T), clean, 3.0, objects=False, style=True, style_p=flat)
    assert Rw["null"][40:76].all()
    # style default does not turn object preference on (a wrap re-entry is another object)
    Rd = ct.follow_ink(dict(T), clean, 3.0, style=True, style_p=style_p)
    assert Rd["null"][40:76].all()


def test_follow_ink_jumps_dash_gaps_when_two_styles():
    """A dashed style plus a neighbouring solid: follow_ink jumps small same-style dash
    gaps (rows in the gap stay null) instead of sliding onto the solid. Single-style
    tracks and jumps longer than the measured gap are unchanged."""
    from pylogdigitizer import curve_tracing as ct
    H, W = 200, 120
    on, off = 8, 8
    period = on + off
    clean = np.zeros((H, W), bool)
    clean[:, 20:27] = True                           # continuous solid
    dash_rows = []
    # regular dashes, then a long gap, then more dashes
    for y0 in list(range(4, 76, period)) + list(range(120, H - on, period)):
        clean[y0:y0 + on, 50:54] = True
        dash_rows.extend(range(y0, y0 + on))
    dash_rows = np.array(dash_rows)
    early = dash_rows[dash_rows < 76]
    late = dash_rows[dash_rows >= 120]
    gap_early = np.array([r for r in range(4, 76) if r not in set(early)])

    style_p = np.full((H, W), 0.15, np.float32)
    style_p[:, 50:54] = 1.0
    style_p[:, 20:27] = 0.15

    def T0():
        x = np.full(H, 51.5)
        x[12:] = 23.5                                # DP slides onto the solid after the first gap
        return dict(rows=np.arange(H) + 0.5, x=x, row0=0, fy=1,
                    off_left=np.zeros(H, bool), off_right=np.zeros(H, bool))

    # requested dashed style, two styles in the track: stay on the dashes
    R = ct.follow_ink(T0(), clean, 3.0, style=True, style_p=style_p, prefer_style="dashed")
    assert not R["null"][early].any(), R["null"][early]
    assert np.allclose(R["x"][early], 51.5, atol=2.0)
    assert R["null"][gap_early].all()                # jumped gaps stay null; no interpolation
    assert np.all(np.abs(R["x"][early] - 23.5) > 10) # never rides the solid
    # the long gap is bigger than the measured 8-row dash gap: do not jump it
    assert R["null"][late].all()

    # dotted request uses the same jump
    Rd = ct.follow_ink(T0(), clean, 3.0, style=True, style_p=style_p, prefer_style="dotted")
    assert not Rd["null"][early].any() and np.allclose(Rd["x"][early], 51.5, atol=2.0)

    # no prefer_style: single-preference jump stays off; the path may slide onto the solid
    Rn = ct.follow_ink(T0(), clean, 3.0, style=True, style_p=style_p)
    solid_rows = np.arange(20, 70)
    assert not Rn["null"][solid_rows].any()
    assert np.allclose(Rn["x"][solid_rows], 23.5, atol=2.0)

    # one style on all ink: jump stays off even with prefer_style="dashed"
    one = np.where(clean, 1.0, 0.5).astype(np.float32)
    Ro = ct.follow_ink(T0(), clean, 3.0, style=True, style_p=one, prefer_style="dashed")
    assert not Ro["null"][solid_rows].any()
    assert np.allclose(Ro["x"][solid_rows], 23.5, atol=2.0)

    # the preferred dotted line can sit far from the solid (BATES LATERAL): DP stays on
    # the solid, but dashed/dotted preference still follows the dots, gap rows null
    far = np.zeros((H, W), bool)
    far[:, 20:27] = True
    far_rows = []
    for y0 in range(4, 76, period):
        far[y0:y0 + on, 90:93] = True
        far_rows.extend(range(y0, y0 + on))
    far_rows = np.array(far_rows)
    far_gap = np.array([r for r in range(4, 76) if r not in set(far_rows)])
    sp = np.full((H, W), 0.15, np.float32)
    sp[:, 90:93] = 1.0
    sp[:, 20:27] = 0.15
    Tf = dict(rows=np.arange(H) + 0.5, x=np.full(H, 23.5), row0=0, fy=1,
              off_left=np.zeros(H, bool), off_right=np.zeros(H, bool))
    Rf = ct.follow_ink(Tf, far, 3.0, style=True, style_p=sp, prefer_style="dashed")
    kept = far_rows[~Rf["null"][far_rows]]
    assert len(kept) >= 0.7 * len(far_rows), (len(kept), len(far_rows), Rf["null"][far_rows])
    assert np.allclose(Rf["x"][kept], 91.0, atol=2.5)
    assert Rf["null"][far_gap].all()
    assert np.all(np.abs(Rf["x"][kept] - 23.5) > 20)


def test_wrap_continuity_nulls_a_wrapped_stretch_that_does_not_join():
    """An edge crossing must join within wrap_tol_div small divisions (default 0.5; 1/10 of
    the track) on the same scale: a wrapped stretch that reappears far from where the curve
    left is null; a looser tolerance keeps it."""
    from pylogdigitizer import curve_tracing as ct
    assert ct.WRAP_TOL_DIV == 0.5
    n, W = 40, 200.0
    x = np.full(n, 195.0)
    wr = np.zeros(n, bool); wr[20:30] = True
    x[20:30] = 3.0                                   # right wrap: 3 + 200 = 203 vs 195 (8 px, 0.4 div) -> joins
    T = dict(x=x.copy(), wrapped=wr, fy=1, null=np.zeros(n, bool),
             off_left=np.zeros(n, bool), off_right=np.zeros(n, bool))
    R = ct.wrap_continuity(T, W, "right")
    assert not R["null"].any() and R["wrap_breaks"] == []
    T["x"] = x.copy(); T["x"][20:30] = 15.0          # 215 vs 195: 20 px = 1.0 div -> fails default 0.5, kept at 1.0
    R = ct.wrap_continuity(dict(T, null=np.zeros(n, bool)), W, "right")
    assert R["null"][20:30].all() and not R["null"][:20].any()
    R = ct.wrap_continuity(dict(T, x=T["x"].copy(), null=np.zeros(n, bool)), W, "right", tol_div=1.0)
    assert not R["null"].any()
    T["x"] = x.copy(); T["x"][20:30] = 60.0          # 260 vs 195: 3.25 divisions -> wrong line at any usual tol
    R = ct.wrap_continuity(T, W, "right")
    assert R["null"][20:30].all() and not R["null"][:20].any()
    R = ct.wrap_continuity(T, W, "right", tol_div=4.0)
    assert not R["null"].any()


def test_wrap_continuity_keeps_a_midtrack_return():
    """A wrapped stretch that joins at the entry, then resumes mid-track on the main scale
    (the value is on scale again, not an opposite-edge re-entry), stays kept at the default
    0.5-division tolerance."""
    from pylogdigitizer import curve_tracing as ct
    n, W = 40, 200.0
    x = np.full(n, 195.0)
    wr = np.zeros(n, bool); wr[20:30] = True
    x[20:30] = 3.0                    # entry joins (3+200 vs 195)
    x[30:] = 140.0                    # mid-track resume, not at the right edge
    T = dict(x=x.copy(), wrapped=wr, fy=1, null=np.zeros(n, bool),
             off_left=np.zeros(n, bool), off_right=np.zeros(n, bool))
    R = ct.wrap_continuity(T, W, "right")
    assert not R["null"].any() and R["wrap_breaks"] == []
    x[30:] = 198.0                    # a real right-edge return that does not join is still nulled
    T = dict(x=x.copy(), wrapped=wr, fy=1, null=np.zeros(n, bool),
             off_left=np.zeros(n, bool), off_right=np.zeros(n, bool))
    # last wrap x=3, main at 198: 3+200-198=5 px (0.25 div) -> joins
    R = ct.wrap_continuity(T, W, "right")
    assert not R["null"].any()
    x[30:] = 160.0                    # near enough to the right edge? 40 px = 2 div, not near -> keep
    T = dict(x=x.copy(), wrapped=wr, fy=1, null=np.zeros(n, bool),
             off_left=np.zeros(n, bool), off_right=np.zeros(n, bool))
    R = ct.wrap_continuity(T, W, "right")
    assert not R["null"].any()
    x[20:30] = 3.0
    x[30:] = 199.0
    x[19] = 195.0
    # force a bad edge return: last wrap at 60, main at 199
    x[20:30] = 60.0
    T = dict(x=x.copy(), wrapped=wr, fy=1, null=np.zeros(n, bool),
             off_left=np.zeros(n, bool), off_right=np.zeros(n, bool))
    R = ct.wrap_continuity(T, W, "right")
    assert R["null"][20:30].all()     # entry already fails (60+200 vs 195)


def test_keep_ink_along_depth_lines_option():
    """A curve running along a depth line for a stretch is erased with the line by default and kept
    with along_lines=True; the line itself goes either way."""
    from pylogdigitizer.separation import remove_straight_grid
    H, W = 600, 300
    ink = np.zeros((H, W), bool)
    for r in range(20, H, 60):
        ink[r:r + 2] = True                          # depth lines, 2 px
    ys = np.arange(H); xc = (150 + 60 * np.sin(ys / 50.0)).astype(int)
    for y in ys:
        ink[y, xc[y] - 3:xc[y] + 3] = True
    ink[259:264, 100:140] = True                     # the curve riding the line at row 260 for 40 px
    off = remove_straight_grid(ink)
    on = remove_straight_grid(ink, along_lines=True)
    assert off[259:264, 105:135].mean() < 0.5 and on[259:264, 105:135].mean() > 0.9
    assert not on[260, 250:290].any()                # the plain line stays erased


def test_follow_edge_wraps_reads_parked_rows():
    """A trace parked at the right edge while the curve wraps: rows where ink comes back in at the
    left edge, joining the line, are read as wrapped; with no ink to join, the rows stay off-scale."""
    from pylogdigitizer import curve_tracing as ct
    H, W = 120, 100
    clean = np.zeros((H, W), bool)
    u = np.r_[np.linspace(60, 98, 40), np.linspace(101, 115, 20), np.linspace(115, 101, 20), np.linspace(98, 70, 40)]
    for y, v in enumerate(u):
        c = int(v) % W; clean[y, max(0, c - 2):min(W, c + 3)] = True
    T = dict(rows=np.arange(H) + 0.5, row0=0, fy=1, x=np.where(u < W, u, W - 0.5), wrapped=np.zeros(H, bool),
             off_left=np.zeros(H, bool), off_right=u >= W)
    R = ct.follow_edge_wraps(T, clean, "right")
    k = np.flatnonzero(u >= W)
    assert R["wrapped"][k].all() and not R["off_right"][k].any()
    assert np.abs(R["x_unwrapped"][k] - (u[k] + 0.5)).max() < 3
    clean[40:80] = False                                   # nothing to join: stays off-scale
    R = ct.follow_edge_wraps(T, clean, "right")
    assert R["off_right"][k].all() and not R["wrapped"][k].any()


def test_follow_edge_wraps_from_line_at_edge():
    """No parked rows: the traced line runs out to the right edge and the tracer jumps back inside.
    The ink coming in at the left edge, joining the line, is read as wrapped; a line riding a border
    column at the edge (no wrapped piece) is left alone."""
    from pylogdigitizer import curve_tracing as ct
    H, W = 120, 100
    clean = np.zeros((H, W), bool)
    u = np.r_[np.linspace(60, 98, 40), np.linspace(101, 115, 20), np.linspace(115, 101, 20), np.linspace(98, 70, 40)]
    for y, v in enumerate(u):
        c = int(v) % W; clean[y, max(0, c - 2):min(W, c + 3)] = True
    x_dp = np.where(u < W, u, 60.0)                        # the tracer went back inside meanwhile
    T = dict(rows=np.arange(H) + 0.5, row0=0, fy=1, x=x_dp, wrapped=np.zeros(H, bool),
             off_left=np.zeros(H, bool), off_right=np.zeros(H, bool))
    R = ct.follow_edge_wraps(T, clean, "right")
    k = np.flatnonzero(u >= W)
    assert R["wrapped"][k[2:-2]].all() and np.abs(R["x_unwrapped"][k[2:-2]] - (u[k[2:-2]] + 0.5)).max() < 3
    assert not R["wrapped"][u < W - 5].any()
    edge = np.zeros((H, W), bool); edge[:, W - 4:] = True; edge[:, 40:45] = True        # border column + a line
    T2 = dict(T, x=np.r_[np.full(30, 42.0), np.full(90, W - 2.0)])
    R2 = ct.follow_edge_wraps(T2, edge, "right")
    assert not R2["wrapped"].any() and (R2["x"] == T2["x"]).all()


def test_heavy_swing_beside_depth_line_is_kept():
    """Row ink shares of a heavy curve swing just above a depth line (measured on a real scan): the
    swing rows fill the row by about half and are not taken as a grid line; the line rows are."""
    from pylogdigitizer.separation import _line_bands
    line = [0.2, 0.31, 0.61, 0.92, 1.0, 1.0, 0.97, 0.83, 0.39, 0.25]
    swing = [0.25, 0.28, 0.33, 0.39, 0.46, 0.53, 0.52, 0.49, 0.43, 0.37, 0.37, 0.38, 0.4, 0.39, 0.33, 0.27, 0.26]
    frac = np.full(31 * 20, 0.15)
    for y in range(10, len(frac) - 12, 31):
        frac[y:y + 10] = line
    y0 = 10 + 31 * 9; frac[y0 - 17:y0] = swing             # right above the line starting at row y0
    bands = _line_bands(frac, 0.35)
    covered = np.zeros(len(frac), bool)
    for p, q in bands:
        covered[p:q] = True
    assert not covered[y0 - 13:y0 - 5].any()               # swing rows stay curve
    assert covered[y0 + 3:y0 + 7].all()                    # the line itself is found


def test_drop_border_strips():
    from pylogdigitizer.curve_tracing import _drop_border_strips
    ink = np.zeros((400, 200), bool); ys = np.arange(400)
    xc = (100 + 40 * np.sin(ys / 50.0)).astype(int)
    for y, x in zip(ys, xc):
        ink[y, x - 2:x + 2] = True
    plain = _drop_border_strips(ink)
    assert (plain == ink).all()                                 # no border column: nothing changes
    ink2 = ink.copy(); ink2[:, 188:] = True; ink2[::2, 183:188] = True   # heavy border + ragged inner edge
    out = _drop_border_strips(ink2)
    assert not out[:, 183:].any() and (out[:, :180] == ink[:, :180]).all()


def test_label_table_values_from_the_depth_map():
    from pylogdigitizer.app.routes import _label_depths
    from types import SimpleNamespace
    dm = dc.fit_depth_map([(1000.0, 1000.0), (4000.0, 2000.0)])       # 3 px/ft
    s = SimpleNamespace(dm=dm)
    rows = [1020.0, 1320.0, 1620.0, 1930.0]                              # labels printed a few px below their line
    assert _label_depths(s, rows) == [1000.0, 1100.0, 1200.0, 1300.0]
    assert _label_depths(SimpleNamespace(dm=None), rows) == [None] * 4
