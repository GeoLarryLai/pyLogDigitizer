# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""0.5.0 app fixes: dataset-profile scales, grid-removed flag, paired LAS does not guide tracing."""
from pathlib import Path
import numpy as np
from pylogdigitizer.workflows import las_depth_range, section_interval_score
from pylogdigitizer.web_editor.app import catalog_runs_for, apply_profile_scales, catalog


ROOT = Path(__file__).resolve().parents[1]


def test_known_interval_picks_nearest_anchor_range_not_extrapolated_sheet():
    """A shallow linear model can extrapolate across a short LAS window; anchors should win."""
    secs = [
        dict(index=0, top=-102, base=3708, row0=0, row1=20000, px_per_ft=3.09,
             anchor_top=0, anchor_base=400),
        dict(index=1, top=2652, base=3402, row0=20000, row1=28000, px_per_ft=7.73,
             anchor_top=2652, anchor_base=3402),
    ]
    lo, hi = 3540.0, 3624.0
    assert section_interval_score(secs[1], lo, hi) > section_interval_score(secs[0], lo, hi)
    assert max(secs, key=lambda c: section_interval_score(c, lo, hi))["index"] == 1


def test_known_interval_prefers_overlapping_anchors():
    secs = [
        dict(index=0, top=0, base=2000, anchor_top=0, anchor_base=2000),
        dict(index=1, top=3500, base=3700, anchor_top=3500, anchor_base=3700),
    ]
    assert max(secs, key=lambda c: section_interval_score(c, 3540, 3624))["index"] == 1
    # equal overlap would still pick a unique best when only one overlaps
    assert section_interval_score(secs[0], 3540, 3624) < 0


def test_las_depth_range_reads_span(tmp_path):
    from pylogdigitizer.las_export import write_las
    d = np.linspace(3540.0, 3624.0, 85)
    p = tmp_path / "ref.las"
    write_las(p, d, {"GR": np.linspace(20, 80, len(d))}, units={"GR": "API"}, well={"WELL": "X"}, depth_unit="FT")
    assert las_depth_range(p) == (3540.0, 3624.0)
    assert las_depth_range(p, "GR") == (3540.0, 3624.0)
    assert las_depth_range(p, "MISSING") == (3540.0, 3624.0)


def test_showcase_profile_scales_apply_to_every_curve():
    runs = catalog_runs_for(ROOT, "EWY_DAN_5.tif")
    assert {r["curve"] for r in runs} == {"GR", "COND", "RES"}
    assert all(r.get("note") for r in runs)
    curves = [
        dict(name="GR", left=0, right=1, type="linear", s=None),
        dict(name="COND", left=0, right=1, type="linear", s=None),
        dict(name="RES", left=0, right=1, type="linear", s=None),
    ]
    apply_profile_scales(curves, runs)
    by = {c["name"]: c for c in curves}
    assert by["GR"]["left"] == 0 and by["GR"]["right"] == 120
    assert by["GR"]["backup"] == (120, 240)
    assert by["GR"]["scale_source"] == "header"
    assert by["COND"]["left"] == 2000 and by["COND"]["right"] == 0
    assert by["COND"]["scale_source"] == "header"
    assert by["RES"]["left"] is None and by["RES"]["right"] is None
    assert by["RES"]["scale_source"] == "assumed"
    assert by["RES"]["scale_frac"] == [0.0, 0.5]
    assert any("assumed" in r for r in by["RES"]["review"])
    assert by["RES"]["scale_note"]
    assert "mid-track" in by["RES"]["scale_note"]


def test_catalog_lists_scale_notes():
    rows = [r for r in catalog(ROOT) if r["curve"] == "RES" and "EWY" in r["well"]]
    assert rows and rows[0]["scale_source"] == "assumed" and rows[0]["note"]


def test_curve_public_hides_assumed_placeholder():
    from pylogdigitizer.app.routes import curve_public

    class S:
        T = None
        anchors = []
        errors = {}
        scale = dict(left=0.0, right=1.0, type="linear", backup=None, wrap_side="right")

    out = curve_public(dict(id="c3", name="RES", scale_source="assumed", left=None, right=None, s=S()))
    assert out["left"] is None and out["right"] is None
    out2 = curve_public(dict(id="c1", name="GR", scale_source="header", left=0, right=120, s=S()))
    assert out2["left"] == 0.0 and out2["right"] == 1.0  # session scale wins when ends were set

def test_shumway_profile_wraps_to_the_right():
    runs = catalog_runs_for(ROOT, "SHUMWAY_4.tif")
    assert len(runs) == 1
    assert runs[0]["settings"]["wrap_side"] == "right"
    assert runs[0]["settings"]["scale"] == [10, 110]


def test_reference_depth_window_is_removed():
    import pylogdigitizer.workflows as wf
    assert not hasattr(wf, "reference_depth_window")


def test_auto_depth_does_not_pass_las_span(tmp_path, monkeypatch):
    """A paired LAS must not be read for section or depth-window picking."""
    from PIL import Image
    from pylogdigitizer.las_export import write_las
    from pylogdigitizer.assisted_tracing import AssistedSession
    from pylogdigitizer import workflows as wf

    seen = {"las": 0, "depth_range": []}
    real_las = wf.las_depth_range

    def wrap_las(*a, **k):
        seen["las"] += 1
        return real_las(*a, **k)

    real_pick = wf._pick_section

    def wrap_pick(*a, **k):
        dr = k["depth_range"] if "depth_range" in k else (a[5] if len(a) > 5 else "missing")
        seen["depth_range"].append(dr)
        return real_pick(*a, **k)

    monkeypatch.setattr(wf, "las_depth_range", wrap_las)
    monkeypatch.setattr(wf, "_pick_section", wrap_pick)

    Image.fromarray(np.full((240, 160), 255, np.uint8)).save(tmp_path / "s.tif")
    d = np.linspace(9000.0, 9100.0, 51)
    las = tmp_path / "ref.las"
    write_las(las, d, {"GR": np.linspace(10, 80, len(d))}, units={"GR": "API"}, well={"WELL": "X"}, depth_unit="FT")
    s = AssistedSession(tmp_path / "s.tif", curve="GR", well="S", auto_layout=False,
                        las_path=las, scale=(0, 150)).open()
    # Even if layout is absent, opening with a LAS must not consult its depth span.
    assert seen["las"] == 0
    if s.L is not None:
        s._auto_depth()
        assert seen["las"] == 0
        assert all(dr is None for dr in seen["depth_range"])


def test_paired_las_does_not_change_section_window_or_trace():
    """The same scan, with and without a paired LAS, must pick the same section,
    use the same default depth window, and produce the same trace."""
    import pytest
    from pylogdigitizer.assisted_tracing import AssistedSession

    scan = ROOT / "example_data/MOBIL_12-1_15-189-20087/227233.tif"
    las = ROOT / "example_data/MOBIL_12-1_15-189-20087"
    las = next(las.glob("*.las"), None)
    if not scan.exists() or las is None:
        pytest.skip("KGS example data not present")

    def snap(las_path):
        s = AssistedSession(scan, curve="DT", well="MOBIL_12-1", las_path=las_path,
                            track="track2", scale=(100, 40), backup=(160, 100),
                            wrap_side="left", first_depth=4000).open()
        if s.track in (s.L.track_names if s.L else []) and s.dm is not None:
            s.set_section(track=s.track)
        if s.pan is not None and "depth_section" not in s.errors and "depth" not in s.errors:
            s.set_scale(100, 40, "linear", backup=(160, 100), wrap_side="left")
            s.auto_trace()
        x = np.asarray(s.T["x"], float) if s.T is not None else None
        rows = tuple(s.section["rows"]) if s.section and s.section.get("rows") else None
        return dict(section=s.depth_section, rows=rows, anchors=list(s.depth_anchors or []),
                    need=s.errors.get("depth_section"), x=x,
                    reason=(s.depth_checks or {}).get("section_reason"))

    a, b = snap(None), snap(las)
    assert a["need"] == b["need"]
    assert a["section"] == b["section"]
    assert a["rows"] == b["rows"]
    assert a["anchors"] == b["anchors"]
    if a["x"] is None or b["x"] is None:
        assert a["x"] is None and b["x"] is None
    else:
        assert a["x"].shape == b["x"].shape
        assert np.allclose(a["x"], b["x"], equal_nan=True, atol=1e-6)
