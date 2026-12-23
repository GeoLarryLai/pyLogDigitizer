# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Bit-for-bit equivalence and cache-hit tests for Phase 1 editor speedup."""
from __future__ import annotations

from collections import OrderedDict
import numpy as np
import pytest

from pylogdigitizer.project import gap_fill as gf
from pylogdigitizer.project import open_project
from pylogdigitizer.project.notebook_editor import TraceEditor
from pylogdigitizer.project.panel_layers import PackedMask, load_packed_mask, mask_rows
from pylogdigitizer.project.pipeline import apply_fixes, get_mask, put_mask


def _make_project(path, *, curves=("GR", "DT"), n=2400, width=200, log_scale=False):
    d = 1000.0 + np.arange(n) * 0.25
    with open_project(path, well="W_CACHE") as st:
        for k, cn in enumerate(curves):
            if log_scale:
                v = 10 ** (1.0 + 0.6 * np.sin(d / 20.0 + k))
                sc = dict(left=0.2, right=2000.0, type="log", backup=None, wrap_side=None)
            else:
                v = 75.0 + 35.0 * np.sin(d / 18.0 + k) + 8.0 * np.sin(d / 3.1)
                sc = dict(left=0.0, right=150.0, type="linear", backup=None, wrap_side=None)
            v[400:425] = np.nan
            v[1200:1220] = np.nan
            key = f"s1/{cn}"
            st.put_array(f"B/{key}/depth", d)
            st.put_array(f"B/{key}/value", v)
            st.put_array(f"B/{key}/source", np.where(np.isfinite(v), 0.0, np.nan))
            x = gf.value_to_x(v, sc, width)
            m = np.zeros((n, width), bool)
            ok = np.isfinite(x)
            cols = np.clip(np.round(x[ok]).astype(int), 0, width - 1)
            rows = np.flatnonzero(ok)
            for dx in (-1, 0, 1):
                m[rows, np.clip(cols + dx, 0, width - 1)] = True
            # Secondary ink branch so retracing to shifted anchors has real ink to follow
            cols2 = np.clip(cols + 28, 0, width - 1)
            m[rows, cols2] = True
            st.put_array(f"B/{key}/x", x)
            st.put_array(f"B/{key}/prow", np.arange(n, dtype=float))
            put_mask(st, f"B/{key}/clean", m)
            put_mask(st, f"B/{key}/panel", m)
            st.put_curve(
                "s1", cn, unit="API", track=1,
                panel_scale=sc, panel_width=width, n=n,
                traced=int(np.isfinite(v).sum()),
                depth_top=float(d[0]), depth_bottom=float(d[-1]), notes=[],
            )
            st.set_stage("B", key, "done")
    return path


def _fresh_uncached(ed: TraceEditor) -> np.ndarray:
    v = ed.v0.copy()
    src = ed.src0.copy()
    clean = get_mask(ed.store, f"B/{ed.key}/clean")
    apply_fixes(ed.store, ed.name, ed.d, v, src, dict(ed._ctx, clean=clean))
    return v


def test_randomized_60_ops_bit_identical(tmp_path):
    """60+ mixed operations must match fresh uncached apply_fixes bit-for-bit after every step."""
    pld = _make_project(tmp_path / "rand.pld")
    rng = np.random.default_rng(42)
    ed = TraceEditor(pld, curve="GR", panel=False)
    try:
        retrace_ids: list[int] = []
        drag_ids: list[int] = []
        range_ids: list[int] = []

        def check(step_name: str):
            got = ed.current()
            ref = _fresh_uncached(ed)
            assert np.array_equal(got, ref, equal_nan=True), f"Mismatch after {step_name}"

        check("initial")

        # 1. Seed 12 retrace dots, including near boundaries and over NaN gaps
        for dd, val, eff in [
            (1000.5, 90.0, 2.0),   # near top boundary
            (1599.0, 60.0, 2.0),   # near bottom boundary
            (1103.0, 80.0, 3.0),   # inside NaN gap (rows 400..425 -> d=1100..1106.25)
            (1200.0, 100.0, 4.0),
            (1206.0, 110.0, 4.0),  # overlaps 1200 (merges into one group)
            (1212.0, 95.0, 4.0),   # extends merged group
            (1300.0, 50.0, 2.5),
            (1306.0, 65.0, 2.5),   # disjoint from 1300 (1302.5 < 1303.5)
        ]:
            a = ed.add_point(dd, val, effect_ft=eff, method="retrace")
            retrace_ids.append(a.id)
            check(f"seed_retrace_{dd}")

        # 2. Bridge 1300 & 1306 to merge them, then delete the bridge to split them back
        bridge = ed.add_point(1303.0, 58.0, effect_ft=2.5, method="retrace")
        check("merge_bridge")
        assert ed.delete_dot(bridge.id)
        check("split_bridge")

        # 3. 50 randomized operations (retrace add/move/del, drag add/move, wrap, void, undo, redo)
        for step in range(50):
            op = rng.choice(["add_ret", "move_ret", "del_ret", "add_drag", "add_wrap", "add_void", "undo", "redo"],
                            p=[0.22, 0.18, 0.10, 0.14, 0.08, 0.08, 0.12, 0.08])
            if op == "add_ret":
                dd = float(rng.uniform(1001.0, 1598.0))
                val = float(rng.uniform(5.0, 145.0))
                eff = float(rng.choice([1.0, 2.0, 4.0, 8.0]))
                a = ed.add_point(dd, val, effect_ft=eff, method="retrace")
                retrace_ids.append(a.id)
            elif op == "move_ret" and retrace_ids:
                live = {a.id for a in ed.anchors() if a.kind == "point" and a.settings.get("method", "retrace") != "drag"}
                retrace_ids = [i for i in retrace_ids if i in live]
                if retrace_ids:
                    aid = int(rng.choice(retrace_ids))
                    ed.move_dot(aid, float(rng.uniform(1001.0, 1598.0)), float(rng.uniform(10.0, 190.0)), snap=bool(step % 2))
            elif op == "del_ret" and retrace_ids:
                live = {a.id for a in ed.anchors() if a.kind == "point" and a.settings.get("method", "retrace") != "drag"}
                retrace_ids = [i for i in retrace_ids if i in live]
                if retrace_ids:
                    aid = retrace_ids.pop(int(rng.integers(0, len(retrace_ids))))
                    ed.delete_dot(aid)
            elif op == "add_drag":
                dd = float(rng.uniform(1005.0, 1590.0))
                val = float(rng.uniform(10.0, 140.0))
                a = ed.add_point(dd, val, effect_ft=float(rng.choice([2.0, 5.0])), method="drag")
                drag_ids.append(a.id)
            elif op == "add_wrap":
                d0 = float(rng.uniform(1010.0, 1560.0))
                a = ed.add_range("wrap", d0, d0 + 6.0, side=str(rng.choice(["left", "right"])))
                range_ids.append(a.id)
            elif op == "add_void":
                d0 = float(rng.uniform(1010.0, 1560.0))
                a = ed.add_range("void", d0, d0 + 4.0)
                range_ids.append(a.id)
            elif op == "undo":
                ed.undo()
            elif op == "redo":
                ed.redo()
            check(f"step_{step}_{op}")

        # 4. clear, undo, revert_all, undo
        ed.clear()
        check("clear")
        ed.undo()
        check("undo_clear")
        ed.revert_all()
        check("revert_all")
        ed.undo()
        check("undo_revert_all")
    finally:
        ed.close()


def test_retrace_cache_hits(tmp_path, monkeypatch):
    """Adding/moving 1 dot among 20 only retraces the affected group; drag/void/undo/redo run 0 retraces."""
    pld = _make_project(tmp_path / "hits.pld")
    ed = TraceEditor(pld, curve="GR", panel=False)
    try:
        # Place 20 disjoint dots spaced 20 ft apart (effect_ft=2.0 -> disjoint)
        ids = []
        for k in range(20):
            a = ed.add_point(1020.0 + k * 20.0, 90.0, effect_ft=2.0, method="retrace")
            ids.append(a.id)
        _ = ed.current()

        calls = []
        orig_corridor = gf.corridor_trace

        def counted_corridor(*args, **kwargs):
            calls.append((args[1], args[2]))
            return orig_corridor(*args, **kwargs)

        monkeypatch.setattr(gf, "corridor_trace", counted_corridor)

        # Adding 1 new disjoint dot -> exactly 1 corridor_trace call
        calls.clear()
        a_new = ed.add_point(1450.0, 85.0, effect_ft=2.0, method="retrace")
        cur_add = ed.current()
        assert len(calls) == 1
        assert np.array_equal(cur_add, _fresh_uncached(ed), equal_nan=True)

        # Moving that dot -> exactly 1 corridor_trace call
        calls.clear()
        ed.move_dot(a_new.id, 1455.0, 120.0, snap=False)
        cur_move = ed.current()
        assert len(calls) == 1
        assert np.array_equal(cur_move, _fresh_uncached(ed), equal_nan=True)

        # Adding a drag dot -> 0 corridor_trace calls
        calls.clear()
        ed.add_point(1100.0, 130.0, effect_ft=3.0, method="drag")
        _ = ed.current()
        assert len(calls) == 0

        # Adding a void range -> 0 corridor_trace calls
        calls.clear()
        ed.add_range("void", 1150.0, 1155.0)
        _ = ed.current()
        assert len(calls) == 0

        # Undo (void), Undo (drag), Undo (move) -> 0 corridor_trace calls (previous group still in LRU!)
        calls.clear()
        ed.undo(); _ = ed.current()
        ed.undo(); _ = ed.current()
        ed.undo(); _ = ed.current()
        assert len(calls) == 0

        # Redo (move) -> 0 corridor_trace calls
        calls.clear()
        ed.redo(); _ = ed.current()
        assert len(calls) == 0
        assert np.array_equal(ed.current(), cur_move, equal_nan=True)
    finally:
        ed.close()


def test_packed_mask_others_and_edge_cases(tmp_path, monkeypatch):
    """PackedMask slicing, others() caching, log scale, r1-r0<1 fallback, and LRU eviction."""
    pld = _make_project(tmp_path / "edge.pld", log_scale=True)
    ed = TraceEditor(pld, panel=False)
    try:
        # PackedMask exact equality with get_mask
        full_bool = get_mask(ed.store, f"B/{ed.key}/clean")
        pm = load_packed_mask(ed.store, f"B/{ed.key}/clean")
        assert isinstance(pm, PackedMask)
        assert pm.shape == full_bool.shape
        assert np.array_equal(pm.rows(10, 45), full_bool[10:45])
        assert np.array_equal(pm[10:45], full_bool[10:45])
        assert np.array_equal(pm[17], full_bool[17])
        assert np.array_equal(pm[10:20, 5:25], full_bool[10:20, 5:25])
        assert np.array_equal(mask_rows(ed.store, f"B/{ed.key}/clean", 10, 45, cache={}), full_bool[10:45])
        assert mask_rows(ed.store, "B/missing/clean", 0, 10, cache={}) is None

        # Log-scale retrace + snap_x + layer_png
        ed.add_point(1100.0, 40.0, effect_ft=3.0, method="retrace")
        assert np.array_equal(ed.current(), _fresh_uncached(ed), equal_nan=True)
        _ = ed.snap_x(1100.0, 100.0)
        png = ed.layer_png("nogrid", 1050.0, 1150.0, 120, 120)
        assert png is not None and len(png[0]) > 0

        # others() caching: second call should not invoke load_traced_curve
        other_name = "GR" if ed.name == "DT" else "DT"
        o1 = ed.others(1000.0, 1200.0, px=200)
        assert len(o1) == 1 and o1[0]["name"] == other_name
        orig_load = ed.store.get_array
        reads = []
        monkeypatch.setattr(ed.store, "get_array", lambda k: (reads.append(k), orig_load(k))[1])
        o2 = ed.others(1000.0, 1200.0, px=200)
        assert o1 == o2 and len(reads) == 0

        # Switching curves clears caches cleanly
        ed.load(1)
        assert ed.name == other_name and len(ed._retrace_cache) == 0 and ed._others_cache is None
    finally:
        ed.close()

    # Degenerate r1 - r0 < 1 fallback + LRU eviction
    clean = np.zeros((10, 50), bool)
    d = np.linspace(100.0, 109.0, 10)
    v = np.linspace(10.0, 90.0, 10)
    prow = np.full(10, 5.0)  # constant prow -> r1 - r0 == 0 < 1
    sc = dict(left=0.0, right=100.0, type="linear")

    class _A:
        def __init__(self, depth_ft, value, eff=1.0):
            self.depth_ft = depth_ft; self.value = value; self.settings = {"effect_ft": eff}

    cache: OrderedDict = OrderedDict()
    anchors = [_A(103.0, 55.0, 0.4), _A(107.0, 77.0, 0.4)]
    nv1, ch1 = gf.retrace_anchors(clean, prow, d, v, sc, anchors, cache=cache, cache_max=1)
    nv2, ch2 = gf.retrace_anchors(clean, prow, d, v, sc, anchors, cache=cache, cache_max=1)
    nv_ref, ch_ref = gf.retrace_anchors(clean, prow, d, v, sc, anchors)
    assert len(cache) == 1
    assert np.array_equal(nv1, nv_ref, equal_nan=True) and np.array_equal(ch1, ch_ref)
    assert np.array_equal(nv2, nv_ref, equal_nan=True) and np.array_equal(ch2, ch_ref)
