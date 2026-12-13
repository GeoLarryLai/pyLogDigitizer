# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Curve and scale rules, post-trace rules and QC (synthetic data only)."""
import numpy as np

from pylogdigitizer.project import curve_rules as cr
from pylogdigitizer.project import qc_rules as qr


def test_names_and_families():
    assert [cr.family_of(n) for n in ("GR", "Gamma Ray", "SP", "ILD", "SFL", "CILD", "DT", "CALI")] == \
        ["GR", "GR", "SP", "RES", "RES", None, "DT", None]
    assert cr.res_rank("ILD") < cr.res_rank("ILM") < cr.res_rank("SFL") and cr.res_rank("CILD") is None
    assert cr.mnemonic("Res. 16in") == "RES__16IN"
    notes = []
    H = cr.clean_header({"curves": [{"label": "GAMMA RAY API"}, {"label": "WE DO NOT GUARANTEE THE ACCURACY OF ANY INTERPRETATION"}]}, notes)
    assert len(H["curves"]) == 1 and notes


def test_wrap_side():
    assert cr.wrap_side_for(0, 150, [150, 300]) == "right"
    assert cr.wrap_side_for(140, 40, [240, 140]) == "left"
    assert cr.wrap_side_for(0, 150, None) is None


def _w(text, x0, x1, y):
    return dict(text=text, x0=x0, x1=x1, y0=y - 7, y1=y + 7)


def test_fix_scales_full_and_half_track():
    H = {"curves": [{"track": "track1", "mnemonic": {"value": "GR"}, "evidence": {"name_y": 100}},
                    {"track": "track2", "mnemonic": {"value": "ILD"}, "evidence": {"name_y": 100}}],
         "tracks": {"track1": {"x": [0, 300], "words": [_w("GR", 130, 170, 100), _w("0", 2, 12, 137), _w("150", 270, 298, 137)]},
                    "track2": {"x": [0, 300], "words": [_w("ILD", 20, 60, 100), _w("0", 2, 12, 137), _w("20", 130, 148, 137)]}}}
    cs = [dict(name="GR", track="track1", type="linear", review=["scale"]), dict(name="ILD", track="track2", type="log", review=["scale"])]
    notes = []
    cr.fix_scales(cs, H, notes)
    assert (cs[0]["left"], cs[0]["right"], cs[0]["scale_frac"], cs[0]["review"]) == (0.0, 150.0, None, [])
    assert cs[1]["type"] == "linear"                       # a printed scale starting at 0 is not logarithmic
    assert (cs[1]["left"], cs[1]["right"], cs[1]["scale_frac"]) == (0.0, 40.0, [0.0, 0.5])


def test_classify_curves():
    ID = {"tracks": {"track1": (0, 300), "track2": (320, 620), "track3": (640, 940)}}
    H = {"tracks": {"track1": {"words": [_w("GAMMA", 10, 80, 50), _w("RAY", 90, 130, 50)]},
                    "track2": {"words": [_w("INDUCTION", 330, 420, 50)]},
                    "track3": {"words": [_w("CONDUCTIVITY", 650, 760, 50)]}}}
    cs = [dict(name="TRACK1_A", track="track1", coverage=0.9, review=[]),
          dict(name="ILD", track="track2", header="ILD INDUCTION RESISTIVITY OHMS", coverage=0.9, review=[]),
          dict(name="CILD", track="track3", header="CONDUCTIVITY MMHOS", coverage=0.9, review=[])]
    cr.classify_curves(cs, ID, H, [])
    assert [(c["name"], c["family"]) for c in cs] == [("GR", "GR"), ("ILD", "RES"), ("CILD", "COND")]
    assert cs[0]["review"] == ["name"]


def test_not_run():
    ID = {"tracks": {"track1": (0, 300)}}
    H = {"tracks": {"track1": {"words": [_w("GAMMA", 10, 80, 50), _w("RAY", 90, 130, 50), _w("NOT", 140, 170, 50), _w("RUN", 180, 210, 50)]}}}
    cs = [dict(name="GR", track="track1", coverage=0.9, review=[])]
    notes = []
    cr.classify_curves(cs, ID, H, notes)
    assert cs[0]["family"] is None and "NOT RUN" in notes[0]


def _grid_panel(h=3000, w=300, top=400):
    pan = np.zeros((h, w), bool)
    pan[top::50, :] = True                                 # regular grid from row 400
    pan[[100, 170, 215, 330], :] = True                    # uneven header table lines above
    pan[:, ::30] = True                                    # vertical grid lines
    return pan


def test_empty_track_and_grid_cut():
    pan = _grid_panel()
    rows = np.arange(0, 3000, 2.0)
    wiggle = 150 + 60 * np.sin(rows / 40)
    assert not cr.empty_track(pan, wiggle)["empty"]
    assert cr.empty_track(pan, np.full(len(rows), 60.0))["empty"]                   # on a grid line
    v = np.ones(len(rows))
    v2, note = cr.grid_cut(pan, rows, v)
    assert np.isnan(v2[rows < 400]).all() and np.isfinite(v2[(rows > 420) & (rows < 2900)]).all() and "removed" in note
    v3, note3 = cr.grid_cut(_grid_panel(top=1500), rows, v)                         # would remove too much: not applied
    assert np.isfinite(v3).all() and "not applied" in note3


def test_qc_flags_and_score():
    d = np.arange(0, 1000, 0.5)
    rng = np.random.default_rng(0)
    v = 60 + 20 * np.sin(d / 15) + rng.normal(0, 0.5, len(d))
    flags, m = qr.qc_curve("GR", v, step_ft=0.5)
    assert m["n_spikes"] == 0 and m["n_excursions"] == 0 and qr.qc_score(m)[1] == "A"
    w = v.copy(); w[500] += 80                             # one spike
    w[1000:1200] += 150                                    # a block on another line (excursion)
    flags, m = qr.qc_curve("GR", w, step_ft=0.5)
    assert flags[500] == 2 and m["n_excursions"] == 1 and (flags[1001:1199] == 4).all()
    assert qr.qc_score(m)[0] < qr.qc_score(qr.qc_curve("GR", v)[1])[0]
    assert qr.qc_score(m, scale_guessed=True)[1] == "C"
    spots = qr.check_spots(d, flags)
    assert spots[0]["flag"] == 4 and 499 <= spots[0]["top"] <= 501


def test_qc_cross_copy():
    d = np.arange(0, 400, 0.5)
    rng = np.random.default_rng(1)
    a = 50 + np.cumsum(rng.normal(0, 1, len(d)))
    b = 2 * a + 5                                          # same wiggles: traced on the same line
    c = 50 + np.cumsum(rng.normal(0, 1, len(d)))
    res = qr.qc_curves({"GR": a, "SP": b, "DT": c})
    assert res["GR"][1]["copy_partner"] == "SP" and res["DT"][1]["copy_frac"] == 0
