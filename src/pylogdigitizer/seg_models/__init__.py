# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""seg_models: pick a scan segmenter, collect your own training data from app fixes, and keep the
models you train next to the bundled one.

The bundled segmenter is the base model ("base", v1). It is never retrained or replaced. Models you
train (fine-tuned from a model, or from scratch) are saved in your project folder::

    <project>/models/segmenter/<name>/
        model.onnx         4-class segmenter (paper, grid, curve, text), same input/output as the base
        meta.json          name, base, from_scratch, steps, samples used, created, held-out scores

Training data written by the app (or by hand, same layout)::

    <project>/training_data/segmenter/<well>__<curve>__<YYYYmmdd-HHMMSS>/
        image.png          ink crop of the curve's track, uint8 (0 = ink, 255 = paper)
        label.png          class per pixel, uint8: 0 paper, 1 grid, 2 curve, 3 text
        trace.csv          final curve after your fixes: row, x (crop pixels), depth_ft, value
        meta.json          format_version, well, scan, curve, track, crop (sheet rows / columns),
                           line_style (solid | dashed | dotted | ""), overlaps (curve names),
                           model (segmenter used for the pixel labels), source, created

    <project>/training_data/straighten/<scan>__<YYYYmmdd-HHMMSS>/
        before.png         scan before straightening (1-bit ink: 0 = ink)
        after.png          the straightened scan, same encoding
        lattice.json       control grid: X, Y (sheet), u, v (straightened), shape
        meta.json          format_version, scan, auto (bool), created, tilt summary

``label.png`` starts from the segmenter's labels; ink within a few pixels of the final curve is
set to curve, so your fixes (dashed pieces, overlaps, crossings) become curve pixels.
"""
from __future__ import annotations
from pathlib import Path
import csv, datetime, json, re
import numpy as np

FORMAT_VERSION = 1
BASE = "base"
CLASSES = ("paper", "grid", "curve", "text")
LINE_STYLES = ("", "solid", "dashed", "dotted")


def models_dir(root) -> Path:
    return Path(root) / "models" / "segmenter"


def data_dir(root) -> Path:
    return Path(root) / "training_data"


def _slug(s) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(s or "")).strip("_") or "x"


def _stamp() -> str:
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S")


# ----------------------------------------------------------------------------- models
def list_models(root) -> list[dict]:
    """The base model first, then every trained model in the project (newest first)."""
    from pylogdigitizer.scan_segmenter import default_model
    out = [dict(name=BASE, label="base v1 (bundled)", path=default_model(), bundled=True)]
    d = models_dir(root)
    found = []
    for m in d.glob("*/model.onnx") if d.exists() else []:
        meta = {}
        try:
            meta = json.loads((m.parent / "meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        found.append(dict(name=m.parent.name, label=m.parent.name, path=str(m), bundled=False, meta=meta,
                          created=meta.get("created", "")))
    return out + sorted(found, key=lambda x: x["created"], reverse=True)


def model_path(root, name: str | None) -> str:
    """Path of model ``name`` ("base" or None = the bundled model)."""
    from pylogdigitizer.scan_segmenter import default_model
    if not name or name == BASE:
        return default_model()
    p = models_dir(root) / _slug(name) / "model.onnx"
    if not p.exists():
        raise FileNotFoundError(f"no trained model named {name!r}")
    return str(p)


def new_model_dir(root, name: str) -> Path:
    """Folder for a new trained model; never the bundled one, never an existing model."""
    name = _slug(name)
    if name == BASE:
        raise ValueError("'base' is the bundled model; pick another name")
    p = models_dir(root) / name
    if (p / "model.onnx").exists():
        raise ValueError(f"a model named {name!r} already exists; pick another name")
    p.mkdir(parents=True, exist_ok=True)
    return p


# ----------------------------------------------------------------------------- training data
def label_from_fix(ink: np.ndarray, labels: np.ndarray | None, rows, xs, half_width: int = 3) -> np.ndarray:
    """Pixel labels for one fixed curve: the segmenter's labels (or grid where none), with ink within
    ``half_width`` px of the final curve set to curve. Consecutive curve samples are joined."""
    import cv2
    ink = np.asarray(ink, bool)
    lab = np.where(ink, 1, 0).astype(np.uint8) if labels is None else np.asarray(labels, np.uint8).copy()
    near = np.zeros(ink.shape, np.uint8)
    r = np.asarray(rows, float); x = np.asarray(xs, float); ok = np.isfinite(r) & np.isfinite(x)
    pts = np.round(np.c_[x, r]).astype(np.int32)
    run = []
    for p, k in zip(pts, ok):
        if k:
            run.append(p)
        elif run:
            cv2.polylines(near, [np.array(run)], False, 1, 2 * half_width + 1); run = []
    if run:
        cv2.polylines(near, [np.array(run)], False, 1, 2 * half_width + 1)
    lab[(near > 0) & ink] = 2
    lab[~ink] = 0
    return lab


def save_sample(root, ink: np.ndarray, label: np.ndarray, trace: dict, meta: dict) -> Path:
    """Write one training sample (layout in the module notes). ``trace``: row, x, depth_ft, value arrays."""
    from PIL import Image
    if np.asarray(label).shape != np.asarray(ink).shape:
        raise ValueError("label and image must have the same shape")
    d = data_dir(root) / "segmenter" / f"{_slug(meta.get('well'))}__{_slug(meta.get('curve'))}__{_stamp()}"
    k = 1
    while d.exists():
        k += 1; d = d.with_name(d.name.split("~")[0] + f"~{k}")
    d.mkdir(parents=True)
    Image.fromarray(np.where(np.asarray(ink, bool), 0, 255).astype(np.uint8)).save(d / "image.png")
    Image.fromarray(np.asarray(label, np.uint8)).save(d / "label.png")
    keys = ("row", "x", "depth_ft", "value")
    cols = [np.asarray(trace.get(k, []), float) for k in keys]
    with open(d / "trace.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(keys)
        for row in zip(*cols):
            w.writerow(["" if not np.isfinite(v) else round(float(v), 3) for v in row])
    m = dict(format_version=FORMAT_VERSION, created=datetime.datetime.now().isoformat(timespec="seconds"), **meta)
    if m.get("line_style", "") not in LINE_STYLES:
        raise ValueError(f"line_style must be one of {LINE_STYLES[1:]}")
    (d / "meta.json").write_text(json.dumps(m, indent=1, default=str), encoding="utf-8")
    return d


def list_samples(root) -> list[Path]:
    d = data_dir(root) / "segmenter"
    return sorted(p for p in d.iterdir() if (p / "label.png").exists()) if d.exists() else []


def load_sample(path) -> dict:
    """{ink (bool), label (uint8), meta} of one sample folder."""
    from PIL import Image
    p = Path(path)
    ink = np.asarray(Image.open(p / "image.png").convert("L")) < 128
    lab = np.asarray(Image.open(p / "label.png"), np.uint8)
    if lab.shape != ink.shape or lab.max(initial=0) > 3:
        raise ValueError(f"{p.name}: label.png must match image.png and hold classes 0-3")
    meta = json.loads((p / "meta.json").read_text(encoding="utf-8")) if (p / "meta.json").exists() else {}
    return dict(ink=ink, label=lab, meta=meta, path=p)


def save_straighten_pair(root, before: np.ndarray, after: np.ndarray, lattice: dict, meta: dict) -> Path:
    """Write a before / after straightening pair (layout in the module notes)."""
    from PIL import Image
    d = data_dir(root) / "straighten" / f"{_slug(meta.get('scan'))}__{_stamp()}"
    d.mkdir(parents=True, exist_ok=True)
    for name, a in (("before.png", before), ("after.png", after)):
        Image.fromarray(~np.asarray(a, bool)).save(d / name)          # 1-bit PNG, ink black
    (d / "lattice.json").write_text(json.dumps(lattice), encoding="utf-8")
    (d / "meta.json").write_text(json.dumps(dict(format_version=FORMAT_VERSION,
                                                 created=datetime.datetime.now().isoformat(timespec="seconds"), **meta),
                                            indent=1, default=str), encoding="utf-8")
    return d


def data_summary(root) -> dict:
    """Counts shown next to the Train button."""
    s = list_samples(root)
    d = data_dir(root) / "straighten"
    pairs = len([p for p in d.iterdir() if (p / "lattice.json").exists()]) if d.exists() else 0
    styles: dict = {}
    for p in s:
        try:
            st = json.loads((p / "meta.json").read_text(encoding="utf-8")).get("line_style") or "untagged"
        except (OSError, ValueError):
            st = "untagged"
        styles[st] = styles.get(st, 0) + 1
    return dict(samples=len(s), straighten_pairs=pairs, line_styles=styles)
