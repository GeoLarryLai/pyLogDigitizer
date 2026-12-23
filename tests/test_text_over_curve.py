# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Text printed or written on a curve: the first automatic trace joins the curve across it, later retraces may use its ink.
Synthetic sheets only (no example data)."""
import numpy as np
import pytest

from pylogdigitizer import ocr_engines, text_over_curve as toc

H, X0, X1 = 2400, 100, 600
TW = X1 - X0
TEXT_ROWS = (1208, 1243)                       # the text sits on the curve here


def test_is_text_like_thresholds():
    ok = dict(text="4400 FT", conf=0.97, w=140, h=34)
    assert toc.is_text_like(**ok)
    assert not toc.is_text_like(**{**ok, "conf": 0.6})                     # not sure what it reads
    assert not toc.is_text_like(**{**ok, "text": "I"})                     # one character
    assert not toc.is_text_like(**{**ok, "text": "Il1|"})                  # a piece of line
    assert not toc.is_text_like(**{**ok, "h": 6}) and not toc.is_text_like(**{**ok, "h": 200})   # too small / too large
    assert not toc.is_text_like(**{**ok, "w": 30, "h": 30})                # not wide
    assert toc.is_text_like(**{**ok, "text": "09-25-83"})


def test_through_trace_and_row_groups():
    x = np.full(100, np.nan); x[20:60] = 50.0
    boxes = [dict(r0=30, r1=40, x0=40, x1=60, conf=0.9), dict(r0=30, r1=40, x0=100, x1=140, conf=0.9), dict(r0=80, r1=90, x0=40, x1=60, conf=0.9)]
    assert toc.through_trace(boxes, x) == boxes[:1]
    near = [dict(r0=10, r1=20), dict(r0=24, r1=30), dict(r0=80, r1=90)]
    assert [len(g) for g in toc.row_groups(near, gap=5)] == [2, 1]


def _sheet(tmp_path, text: bool, beside: bool = False):
    import cv2
    from PIL import Image
    img = np.full((H, 700), 255, np.uint8)
    img[:, X0 - 4:X0] = 0; img[:, X1:X1 + 4] = 0
    rows = np.arange(H); xc = 330 + 50 * np.sin(rows / 30.0)
    cv2.polylines(img, [np.c_[xc, rows].astype(np.int32).reshape(-1, 1, 2)], False, 0, 4)
    if text:
        xt = 366 if beside else int(xc[TEXT_ROWS[0]]) - 80          # beside: right of the curve, the letters never touch it
        from PIL import ImageDraw, ImageFont                 # Pillow draws the same glyphs on every OpenCV version
        pil = Image.fromarray(img); ImageDraw.Draw(pil).text((xt, TEXT_ROWS[1] - 8), "4400 FT", fill=0,
                                                              font=ImageFont.load_default(size=40), anchor="ls")
        img = np.array(pil)
    p = tmp_path / ("beside.tif" if beside else "text.tif" if text else "plain.tif"); Image.fromarray(img).save(p)
    return p, xc


def _session(p, bridge):
    from pylogdigitizer.assisted_tracing import AssistedSession
    s = AssistedSession(str(p), curve="GR", scale=(0, 150), auto_layout=False, track=None, bridge_text=bridge).open()
    s.set_depth_anchors([(0.0, 1000.0), (float(H), 1240.0)])          # 10 px/ft
    s.set_section(box=(float(X0), float(X1)), rows=(0, H))
    s.trace_kw.update(min_area=0, exclude_cols=[(0, 6), (TW - 6, TW + 2)])
    s.auto_trace()
    return s


needs_ocr = pytest.mark.skipif(not toc.available(), reason="OCR engine not installed")


@needs_ocr
def test_first_trace_leaves_out_only_the_glyphs_and_later_retrace_may_use_them(tmp_path):
    p, xc = _sheet(tmp_path, text=True)
    s = _session(p, bridge=True)
    r0 = float(s.T["row0"]); pr = np.asarray(s.T["rows"], float) - r0; x = np.asarray(s.T["x"], float)
    inside = (pr >= TEXT_ROWS[0]) & (pr <= TEXT_ROWS[1])
    truth = xc[np.clip(pr.astype(int), 0, H - 1)] - X0
    assert np.isfinite(x[inside]).all() and np.isfinite(np.asarray(s.values, float)[inside]).all()   # a trace, not a gap
    assert np.abs(x[inside] - truth[inside]).max() < 12                # on the curve, not on the letters
    # only the rows where letters and curve are stuck together are joined, not the whole text box
    box = s._text_cache[1][0]
    joined = sum(b["r1"] - b["r0"] + 1 for b in s.text_boxes)
    assert all(b["conf"] >= toc.CONF_MIN for b in s.text_boxes)
    assert 0 < joined < (box["r1"] - box["r0"] + 1) - 6, (s.text_boxes, box)
    # the text ink and the unmasked cost are still there for later retraces and manual edits
    pan = s.T["traced_panel"] if s.T.get("traced_panel") is not None else s.pan
    assert pan[TEXT_ROWS[0]:TEXT_ROWS[1] + 1].sum() > 400
    assert np.array_equal(s.T["cost"], s.T["cost0"])
    # a later edit may trace through the text: a pin on the first letter holds there
    row = r0 + (TEXT_ROWS[0] + TEXT_ROWS[1]) / 2; col = int(np.flatnonzero(pan[int(row - r0)])[0])
    k = int(np.argmin(np.abs(np.asarray(s.T["rows"], float) - row))); before = float(s.T["x"][k])
    assert abs(before - col) > 20
    s.add_anchor(row, col, snap=False, panel_x=True)
    k = int(np.argmin(np.abs(np.asarray(s.T["rows"], float) - row)))
    assert abs(float(s.T["x"][k]) - col) < abs(before - col) - 10            # pulled onto the letter


@needs_ocr
def test_text_beside_the_curve_is_left_out_without_joining_anything(tmp_path):
    p, xc = _sheet(tmp_path, text=True, beside=True)
    s = _session(p, bridge=True)
    assert s._text_cache[1], "the text box is found"
    assert s.text_boxes == []                                         # letters do not touch the curve: no row is joined
    r0 = float(s.T["row0"]); pr = np.asarray(s.T["rows"], float) - r0; x = np.asarray(s.T["x"], float)
    inside = (pr >= TEXT_ROWS[0]) & (pr <= TEXT_ROWS[1])
    assert np.abs(x[inside] - (xc[np.clip(pr.astype(int), 0, H - 1)] - X0)[inside]).max() < 6
    assert np.array_equal(s.T["cost"], s.T["cost0"])


def test_split_glyphs_keeps_the_curve_ink_and_drops_the_separate_strokes():
    crop = np.zeros((60, 80), bool); crop[:, 38:42] = True; crop[20:41, 55:71] = True      # the curve, and a letter beside it
    glyph, curve, hw = toc.split_glyphs(crop, (0.0, 40.0), (59.0, 40.0))
    assert glyph[20:41, 55:71].all() and not glyph[:, 36:44].any() and curve[:, 38:42].all() and not curve[20:41, 55:71].any()
    assert 1.5 <= hw <= 3
    assert toc.split_glyphs(np.zeros((10, 10), bool), (0.0, 5.0), (9.0, 5.0)) is None


def test_spurs_join_only_the_rows_where_glyph_touches_the_curve():
    crop = np.zeros((60, 80), bool); crop[:, 38:42] = True; crop[30:34, 42:62] = True      # a stroke stuck to the curve
    glyph, curve, hw = toc.split_glyphs(crop, (0.0, 40.0), (59.0, 40.0))
    assert not glyph.any()                                                                    # one ink part: cannot be split by parts
    g, ranges = toc.spurs(curve, np.full(60, 39.5), hw)
    assert g[30:34, 50:62].all() and not g[:20].any() and not g[40:].any()
    assert len(ranges) == 1 and 26 <= ranges[0][0] <= 31 and 33 <= ranges[0][1] <= 38
    assert toc.spurs(curve & False, np.full(60, 39.5), hw)[0] is None


@needs_ocr
def test_sheet_without_text_gives_identical_trace(tmp_path):
    p, _ = _sheet(tmp_path, text=False)
    a, b = _session(p, bridge=True), _session(p, bridge=False)
    assert a.text_boxes == []
    assert np.array_equal(a.T["x"], b.T["x"], equal_nan=True) and np.array_equal(np.asarray(a.values), np.asarray(b.values), equal_nan=True)


def test_bridge_is_off_for_plain_sessions_and_without_ocr(tmp_path, monkeypatch):
    p, _ = _sheet(tmp_path, text=True)
    assert _session(p, bridge=False).text_boxes == []
    monkeypatch.setenv("PYLOGDIGITIZER_OCR", "none")
    assert not toc.available() and _session(p, bridge=True).text_boxes == []



def _well_with_text(path):
    """A stored trace whose first automatic trace was joined across a text box (rows 990-1050), the text ink kept in the mask."""
    from pylogdigitizer.project import open_project
    from pylogdigitizer.project.pipeline import put_mask
    n, width = 2400, 200; d = 1000 + np.arange(n) * 0.25
    x = 100 + 20 * np.sin(np.arange(n) / 120.0); v = x / width * 150
    m = np.zeros((n, width), bool); m[np.arange(n), x.astype(int)] = True
    m[1018:1023, 125:176] = True                                   # a letter stroke of the text
    with open_project(path, well="W1") as st:
        key = "s1/GR"
        st.put_array(f"B/{key}/depth", d); st.put_array(f"B/{key}/value", v); st.put_array(f"B/{key}/source", np.zeros(n))
        st.put_array(f"B/{key}/x", x); st.put_array(f"B/{key}/prow", np.arange(n, dtype=float)); put_mask(st, f"B/{key}/clean", m)
        st.put_curve("s1", "GR", unit="API", panel_scale=dict(left=0.0, right=150.0, type="linear", backup=None, wrap_side=None), panel_width=width,
                     n=n, traced=n, depth_top=float(d[0]), depth_bottom=float(d[-1]), notes=[], text_boxes=[[990, 1050, 120, 180, 95]])
        st.set_stage("B", key, "done")
    return path


def test_editor_shows_bridged_text_and_edits_may_trace_through_it(tmp_path):
    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from pylogdigitizer.trace_editor_app import create_app
    _well_with_text(tmp_path / "W1.pld")
    c = TestClient(create_app(str(tmp_path)), base_url="http://127.0.0.1")
    c.post("/editor/api/open", json={"id": "W1.pld"})
    v = c.get("/editor/api/view", params=dict(top=1240, bottom=1270, px=300)).json()
    assert v["text"] == [[1247.5, 1262.75, 120.0, 180.0]]
    assert c.get("/editor/api/view", params=dict(top=1000, bottom=1100, px=300)).json()["text"] == []
    # a dot on the letter stroke: the editor's retrace follows the stored ink there (no blanking in later edits)
    r = c.post("/editor/api/edit", json=dict(tool="dot", depth=1254.75, x=150.0, method="retrace", window=1.0, spacing=1.0, snap=True)).json()
    assert r["n_edits"] == 1
    cur = c.get("/editor/api/view", params=dict(top=1254, bottom=1256, px=300)).json()["cur"]
    xs = [a for a in cur["v"] if a is not None]
    assert xs and min(abs(a - 150.0) for a in xs) < 8
