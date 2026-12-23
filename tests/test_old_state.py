# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Older notebook-editor state (session settings, hand-edited curves, review flags) is carried into the project file."""
import json

from pylogdigitizer.project.fix_link import import_old_state, old_review_flags
from pylogdigitizer.project.store import ProjectStore


def test_import_old_state(tmp_path):
    d = tmp_path / "scans"; d.mkdir()
    sess = dict(scan="scans/W_s1.tif", curve="GR", well="W", calibration=dict(scale=dict(left=0, right=150, type="linear",
                backup=None, wrap_side="right", use_hatch=False)), section=dict(track="track1"), trace_kw=dict(smooth=0.1),
                anchors=[[10, 20]], trace=[1, 2, 3])
    (d / "W_s1.GR.session.json").write_text(json.dumps(sess), encoding="utf-8")
    (d / "W_s1.status.json").write_text(json.dumps(dict(manual=["GR"], review="GR: scale; RES: name", curves="GR[0-150]")), encoding="utf-8")
    (d / "W_s1.trace.json").write_text("[]", encoding="utf-8")                                   # recomputable output: ignored
    st = ProjectStore(tmp_path / "W.pld", well="W")
    res = import_old_state(st, d, "W_s1")
    assert res == dict(sessions=1, status=1, skipped=[])
    s = st.get_meta("old_settings")["W_s1"]["GR"]
    assert s["trace_kw"] == dict(smooth=0.1) and s["calibration"]["scale"]["right"] == 150 and "trace" not in s and "anchors" not in s
    assert st.get_meta("old_manual") == {"W_s1": ["GR"]}
    assert old_review_flags(st) == {"GR": dict(scale=True, name=False), "RES": dict(scale=False, name=True)}
    assert import_old_state(st, d, "W_s1")["sessions"] == 0                    # already imported: skipped
    st.close()
