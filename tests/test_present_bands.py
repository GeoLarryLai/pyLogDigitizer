# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Present-interval band editing: each band is retraced on its own; gaps stay NaN."""
import time
import numpy as np
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

H, W = 1200, 200
# two curve stretches with a blank middle (and no mid-panel header)
def _xa(r):
    return 80 + 25 * np.sin(np.asarray(r) / 40.0)


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    import cv2
    from PIL import Image
    root = tmp_path_factory.mktemp("bands")
    d = root / "example_data" / "GAP_1"
    d.mkdir(parents=True)
    img = np.full((H, W), 255, np.uint8)
    r_top = np.arange(80, 420)
    r_bot = np.arange(780, 1120)
    cv2.polylines(img, [np.c_[_xa(r_top), r_top].astype(np.int32).reshape(-1, 1, 2)], False, 0, 5)
    cv2.polylines(img, [np.c_[_xa(r_bot), r_bot].astype(np.int32).reshape(-1, 1, 2)], False, 0, 5)
    # a light depth grid so the body is not mistaken for a print block
    img[::40, :] = np.minimum(img[::40, :], 40)
    img[:, 20] = np.minimum(img[:, 20], 40)
    img[:, 100] = np.minimum(img[:, 100], 40)
    img[:, 180] = np.minimum(img[:, 180], 40)
    Image.fromarray(img).save(d / "gap.tif")
    return root


def _session(project, skip_empty=True):
    from pylogdigitizer.assisted_tracing import AssistedSession
    s = AssistedSession(project / "example_data/GAP_1/gap.tif", curve="GR", well="GAP_1",
                        auto_layout=False, scale=(0, 150), trace_kw={"straight_len": 0}).open()
    s.set_depth_anchors([(0, 1000), (H, 1000 + H / 5)])
    s.set_section(box=(0, W), rows=(0, H))
    s.auto_trace(skip_empty=skip_empty)
    return s


def test_auto_trace_finds_two_bands_and_leaves_the_gap_nan(project):
    s = _session(project)
    assert len(s.present_intervals) >= 2
    rows = s.T["rows"]
    # the blank middle should be null
    mid = (rows >= 500) & (rows <= 700)
    assert s.T["null"][mid].all()
    assert np.isnan(np.asarray(s.values, float)[mid]).all()
    # a retrace of everything must not fill the gap
    s.retrace_all()
    assert s.T["null"][mid].all()
    assert np.isnan(np.asarray(s.values, float)[mid]).all()


def test_user_can_split_merge_punch_and_redetect(project):
    s = _session(project)
    first = s.present_intervals[0]
    mid = (first[0] + first[1]) / 2
    s.split_present_interval(mid)
    assert s.present_intervals_user
    assert any(a < mid < b for a, b in zip([iv[1] for iv in s.present_intervals[:-1]],
                                           [iv[0] for iv in s.present_intervals[1:]])) or len(s.present_intervals) >= 3
    # merge back across the split
    s.merge_present_at(mid)
    # punch a gap in the first remaining band
    a, b = s.present_intervals[0]
    s.punch_present_gap(a + 20, a + 80)
    rows = s.T["rows"]
    punched = (rows >= a + 20) & (rows <= a + 80)
    assert s.T["null"][punched].all()
    assert np.isnan(np.asarray(s.values, float)[punched]).all()
    # re-detect drops the user flag and restores scan-detected bands
    s.redetect_present_intervals()
    assert s.present_intervals_user is False
    assert len(s.present_intervals) >= 2


def test_retrace_uses_user_intervals_not_a_whole_section_line(project):
    s = _session(project)
    # keep only the lower band
    lower = s.present_intervals[-1]
    s.set_present_intervals([lower], user=True)
    rows = s.T["rows"]
    top = rows < lower[0] - 1
    assert s.T["null"][top].all()
    assert np.isnan(np.asarray(s.values, float)[top]).all()
    # auto_trace again must honor the user band (not re-detect the upper one)
    s.auto_trace()
    assert s.present_intervals_user
    assert len(s.present_intervals) == 1
    assert abs(s.present_intervals[0][0] - lower[0]) < 2
    rows = s.T["rows"]
    assert s.T["null"][rows < lower[0] - 1].all()


def wait(c, r):
    assert r.status_code == 200, r.text
    jid = r.json()["job"]["id"]
    while (j := c.get(f"/shell/api/jobs/{jid}").json())["state"] == "running":
        time.sleep(0.05)
    assert j["state"] == "done", j
    return j


def test_app_band_editing_routes(project):
    from pylogdigitizer.app import create_app
    app = create_app(str(project)); app.state.testing = True; app.state.auto_straighten = False
    c = TestClient(app, base_url="http://127.0.0.1")
    j = wait(c, c.post("/app/api/open", json=dict(scan="example_data/GAP_1/gap.tif", well="GAP_1", curve="GR",
                                                  auto_layout=False,
                                                  settings=dict(scale=[0, 150], trace_kw={"straight_len": 0}))))
    sid = j["result"]["sid"]
    assert wait(c, c.post(f"/app/api/{sid}/section", json={"box": [0, W], "rows": [0, H]}))["state"] == "done"
    assert wait(c, c.post(f"/app/api/{sid}/depth", json={"mode": "labels", "labels": [[0, 1000], [H, 1240]]}))["state"] == "done"
    p = c.get(f"/app/api/{sid}/present").json()
    assert len(p["intervals"]) >= 2 and p["user"] is False
    ov = c.get(f"/app/api/{sid}/traces").json()
    # traces endpoint wraps overlay; accept either shape
    bands = ov.get("present_intervals") or (ov.get("overlay") or ov).get("present_intervals") if isinstance(ov, dict) else None
    # also try the first curve overlay
    if not bands:
        # /traces may be a list of curve overlays
        if isinstance(ov, dict) and "curves" in ov:
            bands = (ov["curves"] or [{}])[0].get("present_intervals")
        elif isinstance(ov, list) and ov:
            bands = ov[0].get("present_intervals")
    first = p["intervals"][0]
    mid = (first[0] + first[1]) / 2
    wait(c, c.post(f"/app/api/{sid}/present/split", json={"row": mid}))
    p2 = c.get(f"/app/api/{sid}/present").json()
    assert p2["user"] is True
    assert len(p2["intervals"]) > len(p["intervals"]) or any(abs(iv[1] - mid) < 3 or abs(iv[0] - mid) < 3 for iv in p2["intervals"])
    wait(c, c.post(f"/app/api/{sid}/present/merge", json={"row": mid}))
    wait(c, c.post(f"/app/api/{sid}/present/gap", json={"rows": [first[0] + 10, first[0] + 60]}))
    p3 = c.get(f"/app/api/{sid}/present").json()
    # the punched stretch is no longer inside a present band
    punched = first[0] + 30
    assert all(not (a < punched < b) for a, b in p3["intervals"])
    wait(c, c.post(f"/app/api/{sid}/present", json={"intervals": [p["intervals"][-1]]}))
    p4 = c.get(f"/app/api/{sid}/present").json()
    assert p4["user"] and len(p4["intervals"]) == 1
    wait(c, c.post(f"/app/api/{sid}/present/redetect"))
    p5 = c.get(f"/app/api/{sid}/present").json()
    assert p5["user"] is False and len(p5["intervals"]) >= 2
    # retrace_all keeps the gap empty
    wait(c, c.post(f"/app/api/{sid}/retrace_all"))
    p6 = c.get(f"/app/api/{sid}/present").json()
    assert len(p6["intervals"]) >= 2
