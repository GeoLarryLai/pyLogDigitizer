# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Phase 2 memory work: bool tile pyramids (pixel-identical tiles, byte-capped LRU), straighten stage
cache release, bounded editor sessions, segmenter prediction cache release, compact undo/redo."""
import io, pathlib, time
import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _decode(png: bytes) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(png)))


def _reference_pyramid_tiles(img: np.ndarray, tile: int):
    """Old behaviour: full-res level materialised as uint8 (bool -> 0/255), then sliced."""
    import cv2, math
    from PIL import Image
    h, w = img.shape[:2]
    max_level = int(math.ceil(math.log2(max(h, w, 1))))
    full = np.where(img, np.uint8(0), np.uint8(255)) if img.dtype == bool else img
    levels = {max_level: full}
    for lv in range(max_level - 1, -1, -1):
        up = levels[lv + 1]
        levels[lv] = cv2.resize(up, (max(1, -(-up.shape[1] // 2)), max(1, -(-up.shape[0] // 2))), interpolation=cv2.INTER_AREA)
    out = {}
    for lv in range(max_level + 2):
        im = levels[min(lv, max_level)]
        for row in range(-(-im.shape[0] // tile)):
            for col in range(-(-im.shape[1] // tile)):
                t = im[row * tile:(row + 1) * tile, col * tile:(col + 1) * tile]
                b = io.BytesIO(); Image.fromarray(t).save(b, "PNG", compress_level=1)
                out[(lv, col, row)] = b.getvalue()
    return out


@pytest.mark.parametrize("kind", ["bool", "gray", "rgb"])
@pytest.mark.parametrize("shape", [(600, 600), (733, 291), (5, 1100)])
def test_tile_pyramid_pixel_identical_to_unpacked(kind, shape):
    from pylogdigitizer.web_editor.tiles import TilePyramid
    rng = np.random.default_rng(3)
    if kind == "bool":
        img = rng.random(shape) < 0.2
    elif kind == "gray":
        img = rng.integers(0, 256, shape, dtype=np.uint8)
    else:
        img = rng.integers(0, 256, shape + (3,), dtype=np.uint8)
    ref = _reference_pyramid_tiles(img, 128)
    pyr = TilePyramid(img, tile_size=128)
    for key, png in ref.items():
        got = pyr.tile_png(*key)
        assert got == png, key                                   # PNG bytes identical
        assert np.array_equal(_decode(got), _decode(png)), key
    if kind == "bool":
        assert pyr.max_level not in pyr._levels                  # no full-size uint8 copy kept
        assert pyr._full.dtype == bool and pyr._full is img
    with pytest.raises(KeyError):
        pyr.tile_png(pyr.max_level, 999, 999)


def test_tile_cache_byte_lru_eviction_order():
    from pylogdigitizer.web_editor.tiles import TilePyramid
    rng = np.random.default_rng(11)
    img = rng.random((512, 512)) < 0.3
    pyr = TilePyramid(img, tile_size=64)
    lv = pyr.max_level
    sizes = [len(pyr.tile_png(lv, c, r)) for r in range(8) for c in range(8)]
    pyr.clear()
    cap = int(np.median(sizes) * 6)
    pyr.max_cache_bytes = cap
    order = [(lv, c, r) for r in range(8) for c in range(8)]
    for k in order:
        pyr.tile_png(*k)
        assert pyr._cache_bytes == sum(len(v) for v in pyr._cache.values()) <= cap
    assert 0 < len(pyr._cache) < len(order)                      # LRU eviction happened, not a full clear
    # recently used tiles survive; the oldest were evicted one by one
    assert order[-1] in pyr._cache and order[0] not in pyr._cache
    before = list(pyr._cache)
    pyr.tile_png(*before[0])                                     # hit moves to the most-recent end
    assert list(pyr._cache)[-1] == before[0]


def _wait(c, r):
    assert r.status_code == 200, r.text
    jid = r.json()["job"]["id"]
    while (j := c.get(f"/shell/api/jobs/{jid}").json())["state"] == "running":
        time.sleep(0.05)
    assert j["state"] == "done", j
    return j


@pytest.fixture(scope="module")
def crooked(tmp_path_factory):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from PIL import Image
    from test_050 import _rotated_grid
    from pylogdigitizer.app import create_app
    root = tmp_path_factory.mktemp("memproj")
    d = root / "example_data" / "CROOKED_1"; d.mkdir(parents=True)
    ink = _rotated_grid(1.2, H=1600, W=500)
    r = np.arange(1600); x = (250 + 60 * np.sin(r / 120)).astype(int); ink[r, x] = ink[r, x + 1] = ink[r, x + 2] = True
    Image.fromarray(~ink).save(d / "crooked.tif")
    app = create_app(str(root)); app.state.testing = True
    c = TestClient(app, base_url="http://127.0.0.1")
    body = dict(scan="example_data/CROOKED_1/crooked.tif", well="CROOKED_1", curve="GR", auto_layout=False,
                settings=dict(scale=[0, 150]))
    sid = _wait(c, c.post("/app/api/open", json=body))["result"]["sid"]
    return c, app, sid, body


def _stage_tile(c, sid, which):
    return c.get(f"/app/api/{sid}/straighten/preview/{which}_files/0/0_0.png")


def test_drop_stage_cache_releases_stage_pyramids_and_tiles_rebuild_identical(crooked):
    c, app, sid, _ = crooked
    e = app.state.editor.state.sessions[sid]
    codes = {}
    for which in ("original", "grid", "straightened", "evened", "grid_removed"):
        r = _stage_tile(c, sid, which)
        codes[which] = (r.status_code, r.content)
    assert codes["grid"][0] == 200 and codes["straightened"][0] == 200
    store = getattr(e, "stage_tiles", {})
    assert store, "stage pyramids should be cached after viewing"
    stage_only = [p for p in store.values() if p is not getattr(e, "tiles", None) and p is not getattr(e, "grid_tiles", None)]
    main_cached = len(e.tiles._cache)
    r = c.post(f"/app/api/{sid}/drop_stage_cache")
    assert r.status_code == 200
    assert not getattr(e, "stage_tiles", {}), "stage_tiles must be released when leaving the straighten step"
    assert all(not p._levels and not p._cache for p in stage_only)
    assert getattr(e, "sg_warped", None) is None
    assert len(e.tiles._cache) == main_cached                     # main viewer pyramid untouched
    for which, (code, content) in codes.items():                  # rebuilt lazily, identical bytes
        r = _stage_tile(c, sid, which)
        assert (r.status_code, r.content) == (code, content), which


def test_new_well_open_clears_segmenter_prediction_cache(crooked):
    c, app, sid, body = crooked
    from pylogdigitizer import segmentation as sgm
    sgm._PRED_CACHE[("stale",)] = np.zeros((4, 2, 2), np.float32)
    _wait(c, c.post("/app/api/open", json=dict(body, replace_sid=sid)))
    assert ("stale",) not in sgm._PRED_CACHE


def test_editor_sessions_bounded_and_recent_kept(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from pylogdigitizer.web_editor.app import build_app
    import cv2
    from PIL import Image
    d = tmp_path / "example_data" / "SYN_1"; d.mkdir(parents=True)
    img = np.full((1200, 320), 255, np.uint8); r = np.arange(1200)
    cv2.polylines(img, [np.c_[90 + 45 * np.sin(r / 150), r].astype(np.int32).reshape(-1, 1, 2)], False, 0, 6)
    Image.fromarray(img).save(d / "syn.tif")
    app = build_app(str(tmp_path))
    c = TestClient(app, base_url="http://127.0.0.1")
    sids = []
    for _ in range(6):
        r = c.post("/api/sessions", json=dict(scan="example_data/SYN_1/syn.tif", curve="GR", auto_layout=False,
                                              settings={"scale": [0, 150]}, trace=False))
        assert r.status_code == 200, r.text
        sids.append(r.json()["sid"])
    sessions = app.state.sessions
    assert len(sessions) <= 4
    assert sids[-1] in sessions and sids[-2] in sessions          # >= 2 concurrent sessions stay usable
    assert sids[0] not in sessions
    assert c.get(f"/api/sessions/{sids[-2]}").status_code == 200
    assert c.get(f"/api/sessions/{sids[0]}").status_code == 404


def _state_sig(c, sid, e):
    import json
    from pylogdigitizer.app.routes import SNAP_ATTRS
    st = c.get(f"/app/api/{sid}/state").json()
    ov = c.get(f"/core/api/sessions/{sid}/overlay").json()
    attrs = {}
    for cs in [e.s] + [q["s"] for q in e.curves]:
        for k in SNAP_ATTRS + ("T",):
            v = getattr(cs, k, None)
            if isinstance(v, np.ndarray):
                attrs.setdefault(id(cs), []).append((k, v.tobytes(), str(v.dtype)))
            elif isinstance(v, dict) and k == "T":
                attrs.setdefault(id(cs), []).append((k, sorted((kk, vv.tobytes() if isinstance(vv, np.ndarray) else repr(vv)) for kk, vv in v.items())))
            else:
                attrs.setdefault(id(cs), []).append((k, repr(v)))
    st.pop("undo", None); st.pop("redo", None)
    return json.dumps(st, sort_keys=True, default=str), json.dumps(ov, sort_keys=True, default=str), repr(sorted(attrs.values(), key=repr)), getattr(e, "active", None)


def test_compact_undo_redo_restores_exact_states(crooked):
    c, app, _, body = crooked
    sid = _wait(c, c.post("/app/api/open", json=dict(body, straighten=False)))["result"]["sid"]
    e = app.state.editor.state.sessions[sid]
    S = f"/core/api/sessions/{sid}"
    H = int(e.tiles.h)
    sigs = [_state_sig(c, sid, e)]
    edits = [
        ("POST", S + "/section", {"box": [0, int(e.tiles.w)], "rows": [0, H]}),
        ("POST", S + "/depth", {"anchors": [[0, 1000], [H, 1300]]}),
        ("POST", S + "/scale", {"left": 0, "right": 150}),
        ("POST", S + "/anchors", {"row": 800, "x": 60.0}),
        ("POST", S + "/anchors", {"row": 1500, "x": 70.0}),
        ("POST", S + "/scale", {"left": 0, "right": 300}),
        ("POST", S + "/anchors", {"row": 2200, "x": 50.0}),
    ]
    for m, url, js in edits:
        r = c.request(m, url, json=js)
        assert r.status_code == 200, (url, r.text)
        sigs.append(_state_sig(c, sid, e))
    n_undo = len(e.undo.items)
    assert n_undo >= 4
    # walk back through every undo step, then forward through every redo step
    back = [sigs[-1]]
    while e.undo.items:
        assert c.post(f"/app/api/{sid}/undo").status_code == 200
        back.append(_state_sig(c, sid, e))
    fwd = [back[-1]]
    while e.redo.items:
        assert c.post(f"/app/api/{sid}/redo").status_code == 200
        fwd.append(_state_sig(c, sid, e))
    # the sequence of restored states must be the recorded states in reverse / forward order
    assert back[-1] == sigs[0] or len(back) == n_undo + 1
    assert fwd[-1] == sigs[-1]
    recorded = sigs[len(sigs) - len(back):]
    assert back == recorded[::-1]
    assert fwd == recorded
    # undo twice, make a new edit (redo cleared), undo again: still exact
    c.post(f"/app/api/{sid}/undo"); c.post(f"/app/api/{sid}/undo")
    assert c.post(S + "/anchors", json={"row": 1200, "x": 65.0}).status_code == 200
    assert not e.redo.items
    mid = _state_sig(c, sid, e)
    c.post(f"/app/api/{sid}/undo")
    c.post(f"/app/api/{sid}/redo")
    assert _state_sig(c, sid, e) == mid
