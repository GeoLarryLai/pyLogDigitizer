# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Project mode end to end on the paired public KGS example (skipped when example_data is absent)."""
import pathlib

import numpy as np
import pytest

from pylogdigitizer.project import Project
from pylogdigitizer.project.pipeline import apply_fixes, find_log_runs

DATA = pathlib.Path(__file__).resolve().parents[1] / "example_data" / "MOBIL_12-1_15-189-20087"


def test_find_log_runs_synthetic():
    ink = np.zeros((6000, 400), bool)
    ink[1000:4500, [20, 100, 180, 260, 340]] = True        # five track borders over 3500 rows
    runs = find_log_runs(ink)
    assert len(runs) == 1 and abs(runs[0][0] - 1000) <= 50 and abs(runs[0][1] - 4500) <= 50


def test_curve_map_must_be_confirmed(tmp_path):
    msgs = []
    with Project(tmp_path / "W.pld", progress=lambda *a: msgs.append(a)) as P:
        P.store.put_section("s_s1", "scan.tif", 0, 100, triage=dict(selected=True))
        P.store.put_meta("proposal/s_s1", dict(curves=[dict(name="GR", family="GR", track="track1", left=0, right=150,
                                                            review=[], section="s_s1")]))
        assert not P.curve_map_confirmed
        res = P.run(["B"])
        assert res["B"]["waiting"] == 1 and "confirm the proposed curve map (1 curves)" in msgs[-1][3]
        P.confirm_curve_map()
        assert P.curve_map_confirmed and P.store.get_meta("curve_map")[0]["name"] == "GR"


def test_apply_fixes_per_anchor(tmp_path):
    with Project(tmp_path / "W.pld", progress=lambda *a: None) as P:
        st = P.store
        d = np.arange(1000, 1100, 0.5); v = np.full(len(d), 50.0); src = np.zeros(len(d))
        st.add_anchor("s/GR", 1020.0, 80.0, method="drag", effect_ft=2.0)
        st.add_anchor("s/GR", 1060.0, 80.0, method="drag", effect_ft=10.0)
        st.add_anchor("s/GR", 1080.0, kind="void", depth_end_ft=1085.0)
        st.add_anchor("s/GR", 1090.0, 70.0)                                  # retrace: waits for a later step
        info = apply_fixes(st, "s/GR", d, v, src)
        at = lambda x: v[np.argmin(np.abs(d - x))]
        assert at(1020) == 80 and at(1023) == 50                              # 2 ft effect
        assert at(1060) == 80 and at(1065) == 65                              # 10 ft effect, half way
        assert np.isnan(at(1082)) and info["pending_anchors"] == 1


@pytest.mark.skipif(not (DATA / "227233.tif").exists(), reason="example_data not present")
def test_pipeline_end_to_end(tmp_path):
    from pylogdigitizer import qc_compare as qc
    from pylogdigitizer.las_export import read_las
    msgs = []
    with Project(tmp_path / "MOBIL_12-1.pld", progress=lambda *a: msgs.append(a)) as P:
        P.add_scan(DATA / "227233.tif")
        P.set_curve_map([dict(name="DT", unit="US/F", track="track2", left=100, right=40, first_depth=4000, depth_range=[3997, 5707],
                              width=740, backup=[160, 100], wrap_side="left", trace=dict(use_hatch=False))])
        res = P.run()
        assert res["B"]["done"] == 1 and res["D"]["done"] == 1, (res, P.status())
        assert all(a[0] in ("A", "A2", "B", "C", "D", "QC", "edit") for a in msgs)
        las = read_las(tmp_path / "MOBIL_12-1.las")
        assert {"DT", "DT_SRC"} <= set(las.keys())
        ref = read_las(DATA / "MOBIL_12-1_227233_3950-5710.las").df()["DT"].dropna()
        df = las.df()["DT"].dropna()
        c = qc.compare(ref.index.values, ref.values, df.index.values, df.values)
        assert c["aligned"]["r"] > 0.8
        assert P.review_queue() and P.review_queue()[0]["curve"] == "DT"
        from pylogdigitizer.project.pipeline import panel_path
        assert panel_path(P.store, P.store.list_curves()[0]["id"]).exists()      # track image for the notebook editor (cache)
        res2 = P.run()                                                     # resumable: nothing redone
        assert all(r["done"] == 0 and r["failed"] == 0 for r in res2.values()), res2
        P.store.add_anchor("DT", 4500.0, kind="void", depth_end_ft=4510.0)                 # by well-level curve name and depth
        res3 = P.run()                                                     # an anchor reruns C and later stages only
        assert res3["B"]["done"] == 0 and res3["C"]["done"] == 1 and res3["D"]["done"] == 1
        q = P.store.get_meta("qc")["DT"]
        assert q["grade"] in "ABC" and q["family"] is None and len(P.store.get_array("QC/DT/flags")) == len(P.store.get_array("D/depth"))


@pytest.mark.skipif(not (DATA / "227233.tif").exists(), reason="example_data not present")
def test_rules_propose_without_tracing(tmp_path):
    with Project(tmp_path / "M.pld", progress=lambda *a: None) as P:
        P.add_scan(DATA / "227233.tif")
        res = P.run(["A", "A2", "B"])
        assert res["B"]["waiting"] == 1 and not P.store.list_curves()       # nothing traced before confirmation
        sid = P.store.list_sections()[0]["id"]
        prop = P.store.get_meta(f"proposal/{sid}")
        assert prop is not None and all(c["section"] == sid for c in prop["curves"])


def test_stage_b_curve_map_with_section_column(tmp_path, monkeypatch):
    """A curve map row with a section column (as A2 proposes it) traces only that section and stores the
    traced results, even when the row also carries result-like columns (n, notes, ...)."""
    from pylogdigitizer.project import pipeline as pl
    monkeypatch.setattr(pl, "section_image", lambda store, sid: (pathlib.Path("scan.tif"), (0, 100)))
    d = np.arange(1000.0, 1010.0, 0.5)
    with Project(tmp_path / "W.pld", progress=lambda *a: None) as P:
        monkeypatch.setitem(pl.TRACERS, P.settings["trace_method"],
                            lambda img, rows, c, S: dict(depth=d, value=np.full(len(d), 50.0), panel=None))
        for sid in ("s_s1", "s_s2"):
            P.store.put_section(sid, "scan.tif", 0, 100, triage=dict(selected=True))
        P.set_curve_map([dict(name="GR", track="track1", left=0, right=150, section="s_s2", n=3, traced=1,
                              depth_top=1.0, depth_bottom=2.0, notes="old", panel_scale=1, panel_width=1)])
        res = P.run(["B"])
        assert res["B"]["done"] == 1 and res["B"]["failed"] == 0, res
        cur = P.store.list_curves()
        assert [c["id"] for c in cur] == ["s_s2/GR"] and cur[0]["section"] == "s_s2"
        assert cur[0]["info"]["n"] == len(d) and cur[0]["info"]["depth_top"] == 1000.0 and "section" not in cur[0]["info"]
