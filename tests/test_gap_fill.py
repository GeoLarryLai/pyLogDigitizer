# SPDX-License-Identifier: AGPL-3.0-or-later
"""Gap fill levels, anchored re-trace and the hybrid run rules on small synthetic images."""
import numpy as np

from pylogdigitizer import hybrid_trace as H
from pylogdigitizer.project import gap_fill as gf
from pylogdigitizer.project.store import Anchor

SC = dict(left=0.0, right=100.0, type="linear")


def _image(xs, W=100):
    P = np.zeros((len(xs), W), bool)
    for r, x in enumerate(xs):
        P[r, max(0, int(x) - 1):int(x) + 2] = True
    return P


def test_retrace_fills_gap_on_ink_and_guards_range():
    xs = 40 + 10 * np.sin(np.arange(200) / 15.0)
    P = _image(xs); prow = np.arange(200.0); d = 1000 + prow * 0.1
    v = xs.copy(); v[80:120] = np.nan
    fill, log = gf.retrace_gaps(P, prow, d, v, SC, 20.0)
    assert np.isfinite(fill[80:120]).all() and np.nanmax(np.abs(fill[80:120] - xs[80:120])) < 3
    P2 = P.copy(); P2[80:120] = False; P2[80:120, 95:98] = True      # only far-away ink in the gap: not filled
    fill2, _ = gf.retrace_gaps(P2, prow, d, v, SC, 20.0)
    assert not np.isfinite(fill2[80:120]).any()


def test_anchor_retrace_stays_in_its_effect_range():
    xs = np.full(200, 30.0); xs[95:106] = 70.0                          # a spike the trace missed
    P = _image(xs); prow = np.arange(200.0); d = 1000 + prow * 0.1
    v = np.full(200, 30.0)
    a = Anchor(id=1, curve="GR", depth_ft=1010.0, depth_end_ft=None, value=70.0, kind="point",
               settings=dict(effect_ft=1.0, method="retrace"), created=0, modified=0)
    nv, ch = gf.retrace_anchors(P, prow, d, v, SC, [a])
    assert abs(nv[100] - 70) < 3 and ch[100]
    assert not ch[:85].any() and not ch[116:].any()


def test_estimate_fills_short_gaps_only():
    v = np.sin(np.arange(400) / 10.0) * 20 + 50
    v[100:110] = np.nan; v[200:290] = np.nan
    e = gf.estimate_gaps(v, 0.5, 20.0)
    assert np.isfinite(e[100:110]).all() and not np.isfinite(e[200:290]).any()


def test_long_departure_is_a_jump_short_one_a_spike():
    n = 400; d = 1000 + np.arange(n) * 0.1; g = np.full(n, 50.0); p = g.copy()
    p[50:60] = 90                       # 1 ft spike
    p[200:380] = 90                     # 18 ft departure
    pan = np.ones((n, 100), bool); x = np.full(n, 50.0); edge = np.zeros(n, bool)
    keep, runs = H.classify(d, g, p, x, pan, np.arange(n), edge, np.ones(n, bool))
    assert keep[55] and not keep[300]
    assert [r["kind"] for r in runs] == ["spike", "jump"]
