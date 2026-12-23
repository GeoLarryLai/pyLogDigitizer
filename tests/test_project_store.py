# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Project store (.pld) and anchors."""
import json
import sqlite3

import numpy as np
import pytest

from pylogdigitizer.project import ProjectError, open_project


def test_create_reopen_meta_and_wal(tmp_path):
    p = tmp_path / "W1.pld"
    with open_project(p) as st:
        assert st.well == "W1"
        st.put_meta("settings", {"fill": "traced", "step_ft": 0.5})
        assert st.db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    with open_project(p, create=False) as st:
        assert st.get_meta("settings") == {"fill": "traced", "step_ft": 0.5}
        assert st.get_meta("missing", 3) == 3


def test_arrays_roundtrip(tmp_path):
    with open_project(tmp_path / "a.pld") as st:
        arrs = {"f": np.linspace(0, 1, 7), "nan": np.array([1.0, np.nan, 3.0]), "mask": np.eye(4, dtype=bool),
                "i16": np.arange(12, dtype=np.int16).reshape(3, 4), "f32": np.ones((2, 3, 2), np.float32)}
        for k, a in arrs.items():
            st.put_array(f"B/s1/{k}", a)
        for k, a in arrs.items():
            b = st.get_array(f"B/s1/{k}")
            assert b.dtype == a.dtype and b.shape == a.shape
            np.testing.assert_array_equal(b, a)
        assert st.list_arrays("B/s1/") == sorted(f"B/s1/{k}" for k in arrs)
        assert st.list_arrays("B/s1_") == []                     # prefix is literal, no wildcards
        st.put_array("B/s1/f", np.zeros(2))                      # overwrite
        assert st.get_array("B/s1/f").shape == (2,)
        assert st.delete_arrays("B/s1/") == len(arrs)
        with pytest.raises(KeyError):
            st.get_array("B/s1/f")


def test_batch_is_atomic(tmp_path):
    with open_project(tmp_path / "b.pld") as st:
        with pytest.raises(RuntimeError):
            with st.batch():
                st.put_meta("x", 1)
                st.put_array("y", np.ones(3))
                raise RuntimeError("crash")
        assert st.get_meta("x") is None and not st.has_array("y")


def test_sections_curves_stages(tmp_path):
    with open_project(tmp_path / "c.pld") as st:
        st.put_section("scan_s1", "scan.tif", 0, 5000, straightened=False)
        st.update_section("scan_s1", triage={"selected": True})
        assert st.section("scan_s1")["info"] == {"straightened": False, "triage": {"selected": True}}
        cid = st.put_curve("scan_s1", "GR", track="track1", left=0, right=150)
        assert cid == "scan_s1/GR" and st.list_curves("scan_s1")[0]["info"]["right"] == 150
        st.set_stage("B", cid, "done", sig="abc")
        assert st.stage("B", cid)["info"]["sig"] == "abc" and list(st.stage_items("B")) == [cid]


def test_anchor_crud_and_per_anchor_settings(tmp_path):
    with open_project(tmp_path / "d.pld") as st:
        a = st.add_anchor("s1/DT", 4035.0, 92.0, scan_px=(1200.5, 310.0), effect_ft=2.0, method="drag", spacing_ft=0.5)
        b = st.add_anchor("s1/DT", 4070.0, 85.0)                        # defaults
        v = st.add_anchor("s1/DT", 4060.0, kind="void", depth_end_ft=4050.0)
        w = st.add_anchor("s1/DT", 4100.0, kind="wrap", depth_end_ft=4110.0, side="left")
        assert v.depth_ft == 4050.0 and v.depth_end_ft == 4060.0          # range is sorted
        assert a.settings == {"effect_ft": 2.0, "method": "drag", "spacing_ft": 0.5} and a.scan_px == (1200.5, 310.0)
        assert b.settings == {"effect_ft": 1.0, "method": "retrace", "spacing_ft": 1.0}
        st.update_anchor(b.id, effect_ft=5.0)                             # changes only this anchor
        assert st.get_anchor(b.id).settings["effect_ft"] == 5.0
        assert st.get_anchor(a.id).settings["effect_ft"] == 2.0
        assert st.get_anchor(b.id).modified >= st.get_anchor(b.id).created
        assert [x.id for x in st.list_anchors("s1/DT", depth_range=(4055, 4075))] == [v.id, b.id]
        assert [x.id for x in st.list_anchors(kind="wrap")] == [w.id]
        for bad in (dict(kind="point"), dict(kind="void"), dict(kind="wrap", depth_end_ft=1.0),
                    dict(kind="nope", value=1.0), dict(value=1.0, method="x"), dict(value=1.0, effect_ft=0)):
            with pytest.raises(ValueError):
                st.add_anchor("s1/DT", 4000.0, **bad)


def test_undo_redo(tmp_path):
    with open_project(tmp_path / "e.pld") as st:
        a = st.add_anchor("GR", 100.0, 50.0)
        st.update_anchor(a.id, value=60.0, method="drag")
        st.add_anchor("GR", 110.0, 70.0)
        assert st.clear_anchors("GR") == 2 and st.list_anchors("GR") == []
        assert st.undo() == "delete" and len(st.list_anchors("GR")) == 2      # one undo brings both back
        assert st.undo() == "add" and [x.id for x in st.list_anchors("GR")] == [a.id]
        assert st.undo() == "update" and st.get_anchor(a.id).value == 50.0
        assert st.get_anchor(a.id).settings["method"] == "retrace"
        assert st.redo() == "update" and st.get_anchor(a.id).value == 60.0
        st.add_anchor("GR", 120.0, 80.0)                                    # new change drops the redo branch
        assert not st.can_redo() and st.redo() is None
        while st.undo():
            pass
        assert st.list_anchors() == []


def test_history_survives_reopen(tmp_path):
    p = tmp_path / "f.pld"
    with open_project(p) as st:
        st.add_anchor("GR", 100.0, 50.0)
    with open_project(p) as st:
        assert st.undo() == "add" and st.list_anchors() == []


def test_old_session_and_foreign_files(tmp_path):
    old = tmp_path / "W1.pld"
    old.write_text(json.dumps({"scan": "x.tif", "curves": []}), encoding="utf-8")
    with pytest.raises(ProjectError, match="0.5.0 session"):
        open_project(old)
    other = tmp_path / "other.pld"
    sqlite3.connect(other).execute("CREATE TABLE t (x)").connection.close()
    with pytest.raises(ProjectError, match="not a pyLogDigitizer project"):
        open_project(other)
    with pytest.raises(FileNotFoundError):
        open_project(tmp_path / "missing.pld", create=False)
