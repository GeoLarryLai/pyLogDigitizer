# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Fast golden-output checks run on every push (CI). Tiny synthetic data only; all output goes to tmp_path."""
import hashlib
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "example_data"

# sha256 of the traced path (int64 bytes) for the seeded noisy cost below; frozen from v0.7.0
GOLDEN_NOISY_PATH = "316cf1ab43eb517d7776590ed2ee6e8352ed1e069e86ce75605a50d30ce8bd41"


def _noisy_cost(seed=0, rows=240, cols=80):
    rng = np.random.default_rng(seed)
    cost = rng.random((rows, cols))
    xs = np.clip((40 + 18 * np.sin(np.arange(rows) / 15)).astype(int), 0, cols - 1)
    cost[np.arange(rows), xs] *= 0.05
    return cost, xs


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, np.int64)).tobytes()).hexdigest()


def test_python_tracer_golden():
    from pylogdigitizer.curve_tracing import trace
    cost, xs = _noisy_cost()
    p = trace(cost, use="python")
    assert p.shape == (cost.shape[0],)
    assert np.mean(np.abs(p - xs) <= 1) > 0.95
    if GOLDEN_NOISY_PATH:
        assert _sha(p) == GOLDEN_NOISY_PATH


def test_rust_matches_python_tracer():
    from pylogdigitizer import curve_tracing as ct
    if ct.backend() != "rust":
        pytest.skip("Rust tracer not built")
    for seed in range(3):
        cost, _ = _noisy_cost(seed)
        for kw in ({}, {"max_step": 2, "smooth": 0.3}, {"seg_weight": 0.5}):
            assert np.array_equal(ct.trace(cost, use="rust", **kw), ct.trace(cost, use="python", **kw)), (seed, kw)


def test_las_written_values_and_header(tmp_path):
    from pylogdigitizer.las_export import write_las, read_las
    d = np.arange(1000.0, 1100.0, 0.5)
    gr = 60 + 40 * np.sin(d / 7)
    gr[10:15] = np.nan
    p = write_las(tmp_path / "W1.las", d, {"GR": gr}, units={"GR": "API"}, well={"WELL": "W1"})
    assert p.parent == tmp_path
    las = read_las(p)
    assert las.well["WELL"].value == "W1"
    assert las.curves["GR"].unit == "API"
    assert np.allclose(las.index, d)
    out = las["GR"]
    assert np.isnan(out[10:15]).all()
    keep = ~np.isnan(gr)
    assert np.allclose(out[keep], gr[keep], atol=1e-4)


def _tree_hash(folder):
    h = hashlib.sha256()
    for f in sorted(folder.rglob("*")):
        if f.is_file() and f.name != ".DS_Store":
            h.update(str(f.relative_to(folder)).encode())
            h.update(f.read_bytes())
    return h.hexdigest()


def _cli(*args, cwd):
    return subprocess.run([sys.executable, "-m", "pylogdigitizer.cli", *args], cwd=cwd,
                          capture_output=True, text=True, timeout=300)


def test_cli_help_and_backend(tmp_path):
    r = _cli("--help", cwd=tmp_path)
    assert r.returncode == 0 and "project" in r.stdout and "batch" in r.stdout
    r = _cli("backend", cwd=tmp_path)
    assert r.returncode == 0 and r.stdout.strip() in ("rust", "numba", "python")


@pytest.mark.skipif(not EXAMPLE.is_dir(), reason="example_data not present")
def test_cli_info_and_preview_do_not_touch_example_data(tmp_path):
    well = EXAMPLE / "MOBIL_12-1_15-189-20087"
    before = _tree_hash(well)
    r = _cli("info", str(well / "MOBIL_12-1_227233_3950-5710.las"), cwd=tmp_path)
    assert r.returncode == 0
    info = json.loads(r.stdout)
    assert "DT" in info
    out = tmp_path / "prev.png"
    r = _cli("preview", str(well / "227233.tif"), str(out), "--factor", "16", cwd=tmp_path)
    assert r.returncode == 0 and out.stat().st_size > 0
    assert _tree_hash(well) == before
