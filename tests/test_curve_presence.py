# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Curve-presence intervals: gaps are left empty; a reference LAS is not used."""
import numpy as np
import pytest
from pylogdigitizer.curve_presence import (
    close_and_drop, detect_present_intervals, presence_details, trace_skipping_gaps,
    non_grid_stroke, ink_mask,
)


def _panel_two_curves(H=400, W=80, gap=(160, 260)):
    """Synthetic track: vertical+horizontal grid, a stroke in the top and bottom, blank gap."""
    pan = np.zeros((H, W), np.uint8)
    pan[:, ::20] = 1
    pan[::20, :] = 1
    for y in range(40, 140):
        x = int(20 + 25 * np.sin(y / 8.0))
        pan[y, max(0, x - 1):x + 2] = 1
    for y in range(280, 370):
        x = int(45 + 18 * np.sin(y / 10.0))
        pan[y, max(0, x - 1):x + 2] = 1
    return pan


def test_close_and_drop_merges_short_gaps_and_drops_short_islands():
    m = np.zeros(100, bool)
    m[10:20] = True
    m[22:40] = True          # 2-row gap -> merge if min_gap=3
    m[60:65] = True          # 5-row island -> drop if min_keep=6
    m[80:95] = True
    ivs = close_and_drop(m, min_gap=3, min_keep=6)
    assert ivs == [(10, 39), (80, 94)]


def test_detect_present_intervals_uses_supplied_score_not_a_las():
    """Two real stretches and a blank middle, with a fake P(curve) map (no LAS involved)."""
    H, W = 400, 60
    pan = np.zeros((H, W), np.uint8)
    pan[:, 10] = 1  # a vertical grid line through the whole panel
    p = np.zeros((H, W), np.float32)
    p[30:150, 20:24] = 0.9
    p[260:380, 30:34] = 0.9
    # a 8-row noise island in the gap, shorter than 15 ft * 3 px/ft
    p[200:206, 15:18] = 0.95
    ivs = detect_present_intervals(pan, px_per_ft=3.0, curve_prob=p, use_segmenter=False)
    # use_segmenter False would ignore curve_prob if we aren't careful — we passed curve_prob so
    # present_score should still use it.
    assert len(ivs) == 2
    assert ivs[0][0] <= 35 and ivs[0][1] >= 145
    assert ivs[1][0] <= 265 and ivs[1][1] >= 375
    # the noise island in the gap must not become its own interval
    assert all(not (a <= 200 <= b and b - a < 20) for a, b in ivs)


def test_dashed_curve_stays_one_interval():
    """Short paper gaps (dashes) shorter than min_gap_ft stay one present run."""
    H, W = 300, 50
    pan = np.zeros((H, W), np.uint8)
    p = np.zeros((H, W), np.float32)
    y = 20
    while y < 260:
        p[y:y + 8, 20:23] = 0.9     # 8-row dash
        y += 14                      # 6-row gap (~2 ft at 3 px/ft; min_gap is 20 ft)
    ivs = detect_present_intervals(pan, px_per_ft=3.0, curve_prob=p)
    assert len(ivs) == 1
    assert ivs[0][0] <= 30 and ivs[0][1] >= 240


def test_trace_skipping_gaps_nans_the_blank_stretch():
    pan = _panel_two_curves()
    # synthetic curve_prob: high only where we drew the strokes
    p = np.zeros(pan.shape, np.float32)
    p[40:140, :] = 0.9
    p[280:370, :] = 0.9
    calls = []

    def fake_trace(panel, row0, **kw):
        h = np.asarray(panel).shape[0]
        rows = np.asarray(row0, float) + np.arange(h) + 0.5
        calls.append((int(row0), int(row0) + h - 1, h))
        return dict(rows=rows, x=np.full(h, 20.0), null=np.zeros(h, bool),
                    wrapped=np.zeros(h, bool), off_left=np.zeros(h, bool),
                    off_right=np.zeros(h, bool), conf=np.ones(h), fy=1, fx=1, pad=0, row0=float(row0))

    T = trace_skipping_gaps(fake_trace, pan, row0=1000, px_per_ft=3.0, curve_prob=p)
    assert len(calls) == 2
    # the fake tracer was not asked to run on the blank middle
    for a, b, _ in calls:
        mid = set(range(1000 + 160, 1000 + 260))
        assert mid.isdisjoint(range(a, b + 1))
    assert T["null"][160:260].all()
    assert not T["null"][50:130].any()
    assert np.isnan(T["x"][160:260]).all()
    assert np.isfinite(T["x"][50:130]).all()
    assert T.get("presence", {}).get("method") == "segmenter_pmax"


def test_presence_does_not_import_or_call_las_helpers(monkeypatch):
    import pylogdigitizer.workflows as wf
    def boom(*a, **k):
        raise AssertionError("LAS helper must not be used to detect presence")
    monkeypatch.setattr(wf, "las_depth_range", boom, raising=False)
    if hasattr(wf, "reference_depth_window"):
        monkeypatch.setattr(wf, "reference_depth_window", boom)
    pan = np.zeros((80, 40), np.uint8)
    p = np.zeros((80, 40), np.float32)
    p[10:70, 5:8] = 0.9
    ivs = detect_present_intervals(pan, px_per_ft=3.0, curve_prob=p)
    assert ivs and ivs[0][0] < 20 and ivs[0][1] > 60


def test_auto_trace_skip_empty_defaults_on():
    from pylogdigitizer.assisted_tracing import AssistedSession
    from pylogdigitizer.workflows import digitize_curve, open_color_curve
    import inspect
    assert inspect.signature(AssistedSession.auto_trace).parameters["skip_empty"].default is True
    assert inspect.signature(digitize_curve).parameters["skip_empty"].default is True
    assert inspect.signature(open_color_curve).parameters["skip_empty"].default is True


def test_stitch_row_count_matches_hatch_sampling():
    """Full-panel sample count must be H // fy, the same grid hatch_rows uses."""
    from pylogdigitizer.curve_presence import _stitch_traces
    H, fy, row0 = 8213, 1, 0
    pan = np.zeros((H, 40), np.uint8)
    # one interval covering a slice; fy=1
    h = 5000
    T = dict(rows=row0 + np.arange(h) + 0.5, x=np.full(h, 10.0), null=np.zeros(h, bool),
             wrapped=np.zeros(h, bool), off_left=np.zeros(h, bool), off_right=np.zeros(h, bool),
             conf=np.ones(h), fy=fy, fx=1, pad=0, row0=0.0)
    out = _stitch_traces(pan, 0, [(0, h - 1, T)])
    assert len(out["x"]) == H // fy
    # fy=2
    fy = 2
    n_piece = 2000
    T2 = dict(T, fy=fy, rows=row0 + np.arange(n_piece) * fy + fy / 2,
              x=np.full(n_piece, 10.0), null=np.zeros(n_piece, bool),
              wrapped=np.zeros(n_piece, bool), off_left=np.zeros(n_piece, bool),
              off_right=np.zeros(n_piece, bool), conf=np.ones(n_piece))
    out2 = _stitch_traces(pan, 0, [(0, n_piece * fy - 1, T2)])
    assert len(out2["x"]) == H // fy


def test_print_block_is_treated_as_a_gap():
    """A mid-panel header (thick track-spanning bars, no vertical depth grid) is a gap."""
    from pylogdigitizer.curve_presence import presence_details, print_block_intervals
    H, W, ppf = 400, 120, 3.0
    pan = np.zeros((H, W), np.uint8)
    # vertical + horizontal depth grid and a stroke everywhere except the header block
    pan[:, 10::25] = 1
    pan[::15, :] = 1
    for y in range(H):
        x = int(40 + 20 * np.sin(y / 9.0))
        pan[y, max(0, x - 1):x + 2] = 1
    # wipe the grid in the header zone and draw thick full-width bars + 'text' blobs
    pan[80:160] = 0
    for y0 in (85, 100, 120, 140):
        pan[y0:y0 + 6, :] = 1
    pan[108:118, 20:50] = 1
    pan[108:118, 70:100] = 1
    p = np.zeros((H, W), np.float32)
    p[:80, 38:44] = 0.95
    p[160:, 38:44] = 0.95
    # header looks like lettering, not a curve
    p[80:160] = 0.05
    d = presence_details(pan, px_per_ft=ppf, curve_prob=p, use_segmenter=False)
    assert d["print_blocks"], d
    a, b = d["print_blocks"][0]
    assert a <= 90 and b >= 145
    for p0, p1 in d["intervals"]:
        assert p1 < 80 or p0 > 155, (d["intervals"], d["print_blocks"])


def test_grid_and_curve_is_not_a_print_block():
    pan = _panel_two_curves()
    p = np.zeros(pan.shape, np.float32)
    p[40:140, :] = 0.9
    p[280:370, :] = 0.9
    d = presence_details(pan, px_per_ft=3.0, curve_prob=p, use_segmenter=False)
    assert d["print_blocks"] == []
    assert len(d["intervals"]) == 2


def test_each_interval_is_traced_on_its_own_never_the_whole_panel():
    """Even a nearly full-panel band is traced as that band, not as one line across the section."""
    H, W = 200, 60
    pan = np.zeros((H, W), np.uint8)
    calls = []

    def fake_trace(panel, row0, **kw):
        h = np.asarray(panel).shape[0]
        calls.append((int(row0), h, np.asarray(panel).shape))
        rows = np.asarray(row0, float) + np.arange(h) + 0.5
        return dict(rows=rows, x=np.full(h, 10.0), null=np.zeros(h, bool),
                    wrapped=np.zeros(h, bool), off_left=np.zeros(h, bool),
                    off_right=np.zeros(h, bool), conf=np.ones(h), fy=1, fx=1, pad=0, row0=float(row0))

    # one interval that almost covers the panel — must still be a sub-panel trace
    T = trace_skipping_gaps(fake_trace, pan, row0=0, intervals=[(4, H - 6)])
    assert len(calls) == 1
    # the slice may snap to the sampling grid, but it must not be the whole panel
    assert calls[0][0] >= 4 and calls[0][0] + calls[0][1] - 1 <= H - 6
    assert calls[0][2][0] != H
    assert T["null"][:4].all() and T["null"][H - 5:].all()
    assert np.isnan(T["x"][:4]).all()
    # two intervals: two independent calls, gap not traced
    calls.clear()
    T = trace_skipping_gaps(fake_trace, pan, row0=100, intervals=[(10, 50), (120, 180)])
    starts = [c[0] for c in calls]
    assert len(starts) == 2
    assert 110 <= starts[0] <= 120 and 220 <= starts[1] <= 230
    assert T["null"][51:120].all()
    assert np.isnan(T["x"][51:120]).all()


def test_empty_intervals_are_all_nan_and_do_not_call_the_tracer():
    pan = np.zeros((80, 40), np.uint8)
    calls = []

    def fake_trace(panel, row0, **kw):
        calls.append(1)
        raise AssertionError("tracer must not run when there is no present interval")

    T = trace_skipping_gaps(fake_trace, pan, row0=0, intervals=[])
    assert calls == []
    assert np.isnan(T["x"]).all() and T["null"].all()


def test_stitched_trace_has_no_holes_when_interval_is_off_the_fy_grid():
    """A present band that does not start on a fy multiple must still fill every sample in the band."""
    H, W, fy = 200, 40, 2
    pan = np.zeros((H, W), np.uint8)
    # interval starts at an odd row, as real detectors often do
    iv = [(17, 133)]
    def fake_trace(panel, row0, **kw):
        h = np.asarray(panel).shape[0]
        n = h // fy
        rows = np.asarray(row0, float) + np.arange(n) * fy + fy / 2
        return dict(rows=rows, x=np.full(n, 10.0), null=np.zeros(n, bool),
                    wrapped=np.zeros(n, bool), off_left=np.zeros(n, bool),
                    off_right=np.zeros(n, bool), conf=np.ones(n), fy=fy, fx=1, pad=0, row0=float(row0))
    T = trace_skipping_gaps(fake_trace, pan, row0=0, px_per_ft=fy / 0.2, intervals=iv)
    assert T["fy"] == fy
    rows = np.asarray(T["rows"], float)
    inside = (rows >= 18) & (rows <= 132)   # after snap to the fy grid
    assert inside.any() and (not T["null"][inside].any())
    assert np.isfinite(T["x"][inside]).all()
