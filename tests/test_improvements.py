# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tests for P0 & P1 package improvements: jobs cancel/progress, session memory budget,
LRU tile cache, compact undo + SNAP_ATTRS coverage, LAS provenance, worst-first review,
ONNX strip segmentation parity, UI HTML/CSS/JS invariants, and Intel Mac + Py3.14 marker."""
from __future__ import annotations

import hashlib
import re
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "pylogdigitizer"


# ------------------------------------------------------------------ 1. Job cancel & Stage k/K progress
def test_job_stage_progress_and_cancel():
    from pylogdigitizer.app.shell.jobs import Job, JobCancelled, JobRunner

    j = Job("j1", "Demo")
    j.progress(3, 10, "tracing", stage=2, stages=4, stage_name="Trace")
    d = j.as_dict()
    assert d["stage"] == 2 and d["stages"] == 4 and d["stage_name"] == "Trace"
    assert d["n"] == 3 and d["N"] == 10 and d["pct"] == 30 and d["cancelled"] is False

    j.cancel()
    assert j.is_cancelled() is True
    with pytest.raises(JobCancelled):
        j.progress(4, 10, "next")

    runner = JobRunner()
    started = threading.Event()
    gate = threading.Event()

    def slow(job):
        job.progress(1, 5, "step 1", stage=1, stages=2)
        started.set()
        gate.wait(timeout=5.0)
        job.progress(2, 5, "step 2", stage=2, stages=2)
        return {"ok": True}

    job = runner.submit("Slow", slow)
    assert started.wait(timeout=5.0)
    runner.cancel(job.id)
    gate.set()
    done = runner.wait(job.id, timeout=5.0)
    assert done.state == "cancelled"
    assert done.error is None
    assert done.as_dict()["cancelled"] is True


def test_shell_cancel_http_endpoint():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from pylogdigitizer.app.shell.jobs import JobRunner
    from pylogdigitizer.app.shell.server import mount_shell

    app = FastAPI()
    runner = JobRunner()
    mount_shell(app, runner)
    started = threading.Event()
    gate = threading.Event()

    def work(job):
        job.progress(1, 4, "working")
        started.set()
        gate.wait(timeout=5.0)
        job.progress(2, 4, "working")
        return {"ok": True}

    job = runner.submit("HTTP cancel", work)
    assert started.wait(timeout=5.0)
    c = TestClient(app, base_url="http://127.0.0.1")
    r = c.post(f"/shell/api/jobs/{job.id}/cancel")
    assert r.status_code == 200 and r.json()["cancelled"] is True
    gate.set()
    done = runner.wait(job.id, timeout=5.0)
    assert done.state == "cancelled"
    assert c.post("/shell/api/jobs/nonexistent/cancel").status_code == 404


# ------------------------------------------------------------------ 2. Byte-capped LRU tile cache & session eviction
def test_tile_pyramid_lru_byte_cap_and_no_full_bool_copy():
    from pylogdigitizer.web_editor.tiles import TilePyramid

    rng = np.random.default_rng(7)
    ink = rng.random((600, 600)) < 0.25
    pyr = TilePyramid(ink, tile_size=128, max_cache_bytes=20_000)

    # Requesting full-res tiles must NOT store a full-size uint8 copy in _levels[max_level]
    for r in range(4):
        for col in range(4):
            data = pyr.tile_png(pyr.max_level, col, r)
            assert data[:8] == b"\x89PNG\r\n\x1a\n"
            assert pyr._cache_bytes <= pyr.max_cache_bytes
    assert pyr.max_level not in pyr._levels

    # Downsampled level still builds cleanly without storing full-res uint8 copy
    half = pyr.level(pyr.max_level - 1)
    assert half.shape == (300, 300) and half.dtype == np.uint8
    assert pyr.max_level not in pyr._levels

    pyr.clear()
    assert pyr._cache_bytes == 0 and not pyr._cache and not pyr._levels


def test_session_eviction_and_drop_stage_cache(tmp_path):
    from fastapi.testclient import TestClient
    from PIL import Image
    from pylogdigitizer.app import create_app

    ex = tmp_path / "example_data" / "EV_1"
    ex.mkdir(parents=True)
    img = np.full((320, 260), 255, np.uint8)
    img[:, 100:104] = 0
    Image.fromarray(img).save(ex / "ev.tif", dpi=(300, 300))

    app = create_app(str(tmp_path))
    app.state.testing = True
    c = TestClient(app, base_url="http://127.0.0.1")
    body = dict(scan="example_data/EV_1/ev.tif", well="EV_1", curve="GR", auto_layout=False,
                settings=dict(x_range=[10, 250], first_depth=1000.0, label_interval=100.0, use_ocr=False))

    def _open(b):
        j = c.post("/app/api/open", json=b).json()["job"]
        while j["state"] == "running":
            time.sleep(0.02)
            j = c.get(f"/shell/api/jobs/{j['id']}").json()
        assert j["state"] == "done", j
        return j["result"]["sid"]

    sid1 = _open(body)
    sessions = app.state.editor.state.sessions
    assert sid1 in sessions

    # drop_stage_cache clears stage caches cleanly
    sessions[sid1].sg_found_lines = {"grid": {"depth": [], "tracks": []}}
    r = c.post(f"/app/api/{sid1}/drop_stage_cache")
    assert r.status_code == 200 and sessions[sid1].sg_found_lines is None

    # Re-opening with replace_sid evicts sid1
    sid2 = _open(dict(body, replace_sid=sid1))
    assert sid2 in sessions and sid1 not in sessions


# ------------------------------------------------------------------ 3. Compact undo + SNAP_ATTRS coverage
def test_snap_attrs_covers_all_mutable_assisted_session_attributes():
    from pylogdigitizer.assisted_tracing import AssistedSession
    from pylogdigitizer.app.routes import SNAP_ATTRS

    s = AssistedSession("dummy.tif")
    non_snap = {
        "scan_path", "curve", "well", "las_path", "use_ocr", "auto_layout",
        "x_range", "rows_window", "L", "ink", "T",
        "prefer_stroke", "other_ink_cost", "stroke_radius_px", "stroke_weight",
        "_undo", "bridge_text", "_text_cache",
    }
    missing = set(vars(s).keys()) - set(SNAP_ATTRS) - non_snap
    assert not missing, f"Mutable AssistedSession attributes missing from SNAP_ATTRS: {sorted(missing)}"


def test_compact_undo_diff_avoids_pinning_unchanged_arrays():
    from pylogdigitizer.app.routes import _push_compact
    from pylogdigitizer.app.shell.undo import UndoStack

    big_pan = np.zeros((100, 50), np.uint8)
    s0 = {"pan": big_pan, "anchors": [], "curve_id": "c1", "width": 50}
    s1 = {"pan": big_pan, "anchors": [(10, 20)], "curve_id": "c1", "width": 50}
    s2 = {"pan": big_pan, "anchors": [(10, 20), (30, 25)], "curve_id": "c1", "width": 50}

    stack = UndoStack()
    _push_compact(stack, "a1", s0)
    _push_compact(stack, "a2", s1)
    _push_compact(stack, "a3", s2)

    # Older snapshots must NOT retain unchanged pan or width
    assert "pan" not in stack.items[0][1]
    assert "width" not in stack.items[0][1]
    assert stack.items[0][1]["anchors"] == []
    assert "pan" not in stack.items[1][1]
    assert stack.items[1][1]["anchors"] == [(10, 20)]
    # Top snapshot is complete
    assert stack.items[2][1]["pan"] is big_pan

    # Replaying pops from state S3 restores exact anchors at every step
    cur = {"pan": big_pan, "anchors": [(10, 20), (30, 25), (50, 30)], "curve_id": "c1", "width": 50}
    for expected in ([(10, 20), (30, 25)], [(10, 20)], []):
        _, d = stack.pop()
        cur.update(d)
        assert cur["anchors"] == expected
        assert cur["pan"] is big_pan


# ------------------------------------------------------------------ 4. LAS provenance (<CURVE>_SRC + SHA-256 + version)
def test_las_provenance_in_write_las_and_app_export(tmp_path):
    from fastapi.testclient import TestClient
    from PIL import Image
    from pylogdigitizer import __version__
    from pylogdigitizer.app import create_app
    from pylogdigitizer.las_export import read_las, write_las

    # Direct write_las with other section
    d = np.arange(1000.0, 1010.0, 0.5)
    gr = np.linspace(20.0, 80.0, len(d))
    p0 = write_las(tmp_path / "direct.las", d, {"GR": gr}, units={"GR": "API"}, other="test provenance")
    las0 = read_las(p0)
    assert "test provenance" in (las0.other or "")
    assert np.allclose(las0["GR"], gr, atol=1e-4)

    # App LAS export includes <CURVE>_SRC + scan SHA-256 + tool version in ~Other
    ex = tmp_path / "example_data" / "PROV_1"
    ex.mkdir(parents=True)
    img = np.full((360, 240), 255, np.uint8)
    for y in range(20, 340):
        x = int(120 + 25 * np.sin(y / 30.0))
        img[y, x - 1:x + 2] = 0
    scan_path = ex / "prov.tif"
    Image.fromarray(img).save(scan_path, dpi=(300, 300))
    expected_sha = hashlib.sha256(scan_path.read_bytes()).hexdigest()

    app = create_app(str(tmp_path))
    app.state.testing = True
    c = TestClient(app, base_url="http://127.0.0.1")
    j = c.post("/app/api/open", json=dict(
        scan="example_data/PROV_1/prov.tif", well="PROV_1", curve="GR", auto_layout=False,
        settings=dict(x_range=[10, 230], first_depth=1000.0, label_interval=100.0, use_ocr=False),
    )).json()["job"]
    while j["state"] == "running":
        time.sleep(0.02)
        j = c.get(f"/shell/api/jobs/{j['id']}").json()
    assert j["state"] == "done", j
    sid = j["result"]["sid"]

    j_s = c.post(f"/app/api/{sid}/section", json={"box": [10, 230], "rows": [0, 360]}).json()["job"]
    while j_s["state"] == "running":
        time.sleep(0.02); j_s = c.get(f"/shell/api/jobs/{j_s['id']}").json()
    assert j_s["state"] == "done", j_s
    j_d = c.post(f"/app/api/{sid}/depth", json={"mode": "labels", "labels": [[0, 1000.0], [360, 1100.0]]}).json()["job"]
    while j_d["state"] == "running":
        time.sleep(0.02); j_d = c.get(f"/shell/api/jobs/{j_d['id']}").json()
    assert j_d["state"] == "done", j_d
    res = c.post(f"/app/api/{sid}/export/las")
    assert res.status_code == 200, res.text
    las_path = Path(res.json()["written"][0])
    las = read_las(las_path)
    assert "GR" in las.keys() and "GR_SRC" in las.keys()
    assert las.curves["GR_SRC"].unit == "flag"
    assert expected_sha in (las.other or "")
    assert __version__ in (las.other or "")


# ------------------------------------------------------------------ 5. Worst-first review sorting
def test_well_index_sorts_worst_qc_first(tmp_path):
    from pylogdigitizer.project.store import ProjectStore
    from pylogdigitizer.trace_editor_app.well_index import WellIndex

    def _make_pld(name: str, score: float | None, grade: str, reviewed: bool):
        p = tmp_path / f"{name}.pld"
        st = ProjectStore(p, well=name)
        st.put_section("s1", "scan.tif", 0, 100)
        cid = st.put_curve("s1", "GR", track="track1", unit="API")
        st.put_array(f"B/{cid}/depth", np.array([1000.0, 1001.0]))
        if score is not None:
            st.put_meta("qc", {"GR": {"score": score, "grade": grade}})
        if reviewed:
            st.put_meta("nb_reviewed", [cid])
        st.close()

    _make_pld("Alpha_Good", 92.0, "A", False)
    _make_pld("Zeta_Worst", 38.5, "D", False)
    _make_pld("Beta_Mid", 64.0, "C", False)
    _make_pld("Gamma_Done", 20.0, "D", True)
    _make_pld("Delta_Unscored", None, "", False)

    rows = WellIndex(tmp_path).listing()
    names = [r["name"] for r in rows]
    assert names == ["Zeta_Worst", "Beta_Mid", "Alpha_Good", "Delta_Unscored", "Gamma_Done"]
    assert rows[0]["min_score"] == 38.5 and rows[0]["qc_grade"] == "D"


# ------------------------------------------------------------------ 6. ONNX strip segmentation parity
def test_onnx_strip_segmenter_parity_with_full_image(monkeypatch):
    from pylogdigitizer import scan_segmenter as sg

    class _FakeInput:
        name = "ink"

    class _FakeSession:
        def get_inputs(self):
            return [_FakeInput()]

        def run(self, _outputs, feeds):
            x = feeds["ink"]  # (1, 1, t, t)
            shifted = np.roll(x, 1, axis=2) + np.roll(x, -1, axis=3)
            c0 = 1.5 - 3.0 * x
            c1 = 0.2 * shifted
            c2 = 3.5 * x - 0.5
            c3 = 0.1 * (1.0 - x)
            return [np.concatenate([c0, c1, c2, c3], axis=1).astype(np.float32)]

    monkeypatch.setattr(sg, "_session", lambda _mp: _FakeSession())

    rng = np.random.default_rng(42)
    ink = rng.random((317, 423)) < 0.28
    tile, overlap, mult = 128, 32, 8

    # Reference full-image implementation
    H, W = ink.shape
    t = max(mult, (min(tile, max(H, W)) + mult - 1) // mult * mult)
    Hp, Wp = max(H, t), max(W, t)
    x = np.zeros((Hp, Wp), np.float32); x[:H, :W] = ink
    step = max(t - overlap, 1)
    ys = sorted({*range(0, Hp - t + 1, step), Hp - t})
    xs = sorted({*range(0, Wp - t + 1, step), Wp - t})
    r = np.minimum(np.arange(t) + 1, np.arange(t)[::-1] + 1).astype(np.float32)
    w2 = np.minimum.outer(np.minimum(r, overlap / 2 + 1), np.minimum(r, overlap / 2 + 1))
    sess = _FakeSession()
    acc = np.zeros((4, Hp, Wp), np.float32)
    wsum = np.zeros((Hp, Wp), np.float32)
    for y0 in ys:
        for x0 in xs:
            z = sess.run(None, {"ink": x[None, None, y0:y0 + t, x0:x0 + t]})[0][0]
            acc[:, y0:y0 + t, x0:x0 + t] += sg._softmax(z) * w2
            wsum[y0:y0 + t, x0:x0 + t] += w2
    ref_probs = (acc / wsum)[:, :H, :W]
    ref_lab = ref_probs.argmax(0).astype(np.uint8)
    ref_lab[~ink] = 0
    ref_cp = ref_probs[2].astype(np.float32)

    got_probs = sg.segment_scan(ink, "fake.onnx", tile=tile, overlap=overlap, mult=mult)
    got_lab = sg.label_scan(ink, "fake.onnx", tile=tile, overlap=overlap, mult=mult)
    got_cp = sg.curve_probability(ink, "fake.onnx", tile=tile, overlap=overlap, mult=mult)

    assert np.allclose(got_probs, ref_probs, atol=1e-6)
    assert np.array_equal(got_lab, ref_lab)
    assert np.allclose(got_cp, ref_cp, atol=1e-6)


# ------------------------------------------------------------------ 7. UI HTML/CSS/JS invariants
def test_ui_html_css_js_improvements():
    shell_css = (SRC / "app" / "shell" / "static" / "shell.css").read_text(encoding="utf-8")
    shell_js = (SRC / "app" / "shell" / "static" / "shell.js").read_text(encoding="utf-8")
    app_html = (SRC / "app" / "static" / "index.html").read_text(encoding="utf-8")
    app_js = (SRC / "app" / "static" / "app.js").read_text(encoding="utf-8")

    assert "button.primary{" in shell_css
    assert "#cancelBtn" in shell_css and "#jobBox" in shell_css
    assert "/shell/api/jobs/" in shell_js and "/cancel" in shell_js
    assert "Stage " in shell_js
    assert "x.disabled = true" in shell_js

    assert 'id="cancelBtn"' in app_html and 'id="jobBox"' in app_html
    assert 'id="resetCurveBtn"' in app_html and 'id="clearBtn"' in app_html
    assert 'class="sep"' in app_html
    assert 'class="sw"' in app_html

    assert not re.search(r"\bprompt\s*\(", app_js), "Browser prompt() should be replaced by inlinePopover"
    assert "Open & analyse (replaces current)" not in app_js
    assert '"Open scan"' in app_js
    assert '{id: "fix", title: "Fix"}' in app_js
    assert "pip install onnxruntime rapidocr" in app_js


# ------------------------------------------------------------------ 8. pyproject.toml Intel Mac + Python 3.14 marker
def test_pyproject_intel_mac_py314_platform_marker():
    from packaging.requirements import Requirement

    tomllib = pytest.importorskip("tomllib")                          # standard library from Python 3.11
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    deps = data["project"]["dependencies"]
    ocr_reqs = [Requirement(d) for d in deps if d.startswith(("onnxruntime", "rapidocr"))]
    assert len(ocr_reqs) == 2

    intel_314 = {"platform_system": "Darwin", "platform_machine": "x86_64", "python_version": "3.14"}
    other_envs = [
        {"platform_system": "Darwin", "platform_machine": "x86_64", "python_version": "3.13"},
        {"platform_system": "Darwin", "platform_machine": "arm64", "python_version": "3.14"},
        {"platform_system": "Linux", "platform_machine": "x86_64", "python_version": "3.14"},
        {"platform_system": "Linux", "platform_machine": "aarch64", "python_version": "3.14"},
        {"platform_system": "Windows", "platform_machine": "AMD64", "python_version": "3.14"},
    ]
    for req in ocr_reqs:
        assert req.marker is not None
        assert not req.marker.evaluate(intel_314), f"{req} should skip Intel Mac + Py 3.14"
        for env in other_envs:
            assert req.marker.evaluate(env), f"{req} should install on {env}"
