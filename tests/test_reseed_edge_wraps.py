"""Opposite-edge wrap re-seed (toggle, default off): path near an edge plus a
strong unconnected stroke at the other edge is treated as a wrap."""
import numpy as np

from pylogdigitizer.curve_tracing import reseed_opposite_edge_wraps, trace_track


def _T(x, wrap_flags=None, fy=2, W=200):
    n = len(x)
    wr = np.zeros(n, bool) if wrap_flags is None else np.asarray(wrap_flags, bool)
    return dict(
        x=np.asarray(x, float), wrapped=wr, rows=np.arange(n) * fy + fy / 2.0,
        row0=0, fy=fy, off_left=np.zeros(n, bool), off_right=np.zeros(n, bool),
        params=dict(px_per_ft=10.0),
    )


def test_reseed_jumps_to_opposite_stroke_and_stays_wrapped_until_it_ends():
    H, W, fy = 400, 200, 2
    ink = np.zeros((H, W), bool)
    ink[:80, 150:155] = True                          # main, near the right edge
    ink[80:90, 155:199] = True                        # runs out at the right
    ink[100:220, 8:40] = True                         # unconnected backup on the left
    ink[240:400, 140:155] = True                      # later main-scale curve on the right
    n = H // fy
    x = np.full(n, 152.0)
    x[40:50] = 190.0                                  # path stuck at the right edge
    T = _T(x, fy=fy, W=W)
    out = reseed_opposite_edge_wraps(T, ink, "right", px_per_ft=10.0)
    # samples covering the left stroke (~rows 100-220)
    mid = (np.arange(n) * fy + 1 >= 110) & (np.arange(n) * fy + 1 < 210)
    assert mid.any() and out["wrapped"][mid].mean() > 0.8
    assert float(np.median(out["x"][mid])) < 50
    # after the left stroke ends, wrap state is off
    late = np.arange(n) * fy + 1 >= 250
    assert late.any() and not out["wrapped"][late].any()


def test_reseed_does_not_jump_a_continuous_crossing():
    H, W, fy = 300, 200, 2
    ink = np.zeros((H, W), bool)
    y = np.arange(H)
    x_true = np.clip(40 + y * 0.4, 0, W - 3).astype(int)   # one stroke crossing left to right
    ink[y, x_true] = ink[y, x_true + 1] = True
    n = H // fy
    xs = x_true[np.arange(n) * fy + 1].astype(float)
    T = _T(xs, fy=fy, W=W)
    out = reseed_opposite_edge_wraps(T, ink, "right", px_per_ft=10.0)
    assert not np.asarray(out["wrapped"]).any()
    assert float(np.median(np.abs(out["x"] - xs))) < 2


def test_trace_track_reseed_flag_defaults_on_and_can_be_turned_off():
    H, W = 240, 160
    ink = np.zeros((H, W), bool)
    ink[:, 70:74] = True
    on = trace_track(ink, 0, fy=2, min_area=0, wrap="right")
    off = trace_track(ink, 0, fy=2, min_area=0, wrap="right", reseed_edge_wraps=False)
    assert on["params"]["reseed_edge_wraps"] is True
    assert off["params"]["reseed_edge_wraps"] is False


def test_wrap_state_ends_with_the_stroke_and_a_later_wrap_is_kept():
    """Leftover wrap flags after a wrap stroke ends go off; a later wrap is kept."""
    H, W, fy = 600, 200, 2
    ink = np.zeros((H, W), bool)
    ink[:60, 150:155] = True
    ink[60:80, 155:199] = True                 # first exit at the right
    ink[90:160, 8:45] = True                   # first wrap on the left
    ink[200:230, 150:199] = True               # back at the right
    ink[240:320, 8:45] = True                  # later wrap on the left
    ink[360:600, 140:155] = True               # late main-scale curve on the right
    n = H // fy
    x = np.full(n, 152.0)
    x[30:40] = 190.0                           # path at the exit to start the first wrap
    x[90:100] = 20.0                           # leftover path stuck at the entry edge
    wr0 = np.zeros(n, bool)
    wr0[45:100] = True                         # same wrap run, leftover tail after the close-out
    x[100:120] = 190.0                         # returned to the exit edge
    T = _T(x, wrap_flags=wr0, fy=fy, W=W)
    out = reseed_opposite_edge_wraps(T, ink, "right", px_per_ft=10.0)
    first = (np.arange(n) * fy + 1 >= 100) & (np.arange(n) * fy + 1 < 150)
    leftover = (np.arange(n) * fy + 1 >= 181) & (np.arange(n) * fy + 1 < 200)
    later = (np.arange(n) * fy + 1 >= 250) & (np.arange(n) * fy + 1 < 310)
    late = np.arange(n) * fy + 1 >= 380
    assert first.any() and out["wrapped"][first].mean() > 0.8
    assert leftover.any() and not out["wrapped"][leftover].any()
    assert later.any() and out["wrapped"][later].mean() > 0.8
    assert late.any() and not out["wrapped"][late].any()


