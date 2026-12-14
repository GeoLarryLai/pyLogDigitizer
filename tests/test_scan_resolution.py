# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Scans are read in one 300 dpi working frame, whatever their resolution (small synthetic images)."""
import numpy as np
from PIL import Image

from pylogdigitizer.scan_io import load_ink, load_rgb, read_info, scan_resolution, set_scan_dpi


def _sheet(scale: int = 1) -> np.ndarray:
    a = np.full((300 * scale, 200 * scale), 255, np.uint8)
    a[:, 50 * scale:52 * scale] = 0                       # a 2 px (at 300 dpi) vertical line
    a[100 * scale:103 * scale, :] = 0                     # a 3 px horizontal line
    return a


def test_300_dpi_read_as_is(tmp_path):
    p = tmp_path / "a.tif"; Image.fromarray(_sheet()).save(p, dpi=(300, 300))
    assert scan_resolution(p)["source"] == "file" and scan_resolution(p)["note"] == ""
    assert np.array_equal(load_ink(p), _sheet() < 128)


def test_200_to_400_dpi_read_as_is(tmp_path):
    for d in (200, 400):
        p = tmp_path / f"n{d}.tif"; Image.fromarray(_sheet()).save(p, dpi=(d, d))
        assert scan_resolution(p)["scale"] == (1.0, 1.0) and read_info(p)["scan_dpi"] == d
        assert np.array_equal(load_ink(p), _sheet() < 128)


def test_600_and_150_dpi_resampled_to_300(tmp_path):
    ref = _sheet() < 128
    p6 = tmp_path / "b.tif"; Image.fromarray(_sheet(2)).save(p6, dpi=(600, 600))
    assert read_info(p6)["width"] == 200 and read_info(p6)["scan_dpi"] == 600
    assert np.array_equal(load_ink(p6), ref) and load_rgb(p6, (0, 0, 100, 150)).shape == (150, 100, 3)
    p1 = tmp_path / "c.png"; Image.fromarray(_sheet()[::2, ::2]).save(p1, dpi=(150, 150))
    ink = load_ink(p1)
    assert ink.shape == ref.shape and abs(int(ink[:, 45:58].sum(1).mean()) - 2) <= 1


def test_unknown_or_screen_dpi_assumed_300_with_note(tmp_path):
    for name, kw in (("d.png", {}), ("e.png", dict(dpi=(72, 72))), ("f.png", dict(dpi=(5000, 5000)))):
        p = tmp_path / name; Image.fromarray(_sheet()).save(p, **kw)
        r = scan_resolution(p)
        assert r["source"] == "assumed" and r["scale"] == (1.0, 1.0) and "assumed 300 dpi" in r["note"]
        assert np.array_equal(load_ink(p), _sheet() < 128)
    p = tmp_path / "g.png"; Image.fromarray(_sheet(2)).save(p)
    set_scan_dpi(p, 600)
    try:
        assert scan_resolution(p)["source"] == "set by hand" and load_ink(p).shape == (300, 200)
    finally:
        set_scan_dpi(p, None)
