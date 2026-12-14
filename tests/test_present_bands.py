# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Present-interval band editing: each band is retraced on its own; gaps stay NaN."""
import numpy as np
import pytest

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
