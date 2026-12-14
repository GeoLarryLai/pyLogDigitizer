# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""cli: command-line entry point `pylogdigitizer`."""
from __future__ import annotations
import argparse, json

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="pylogdigitizer")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("info", help="scan or LAS info"); s.add_argument("path")
    s = sub.add_parser("preview", help="downsampled PNG of a scan"); s.add_argument("path"); s.add_argument("out"); s.add_argument("--factor", type=int, default=8)
    for nm in ("editor", "serve"):   # 'serve' kept as an alias
        s = sub.add_parser(nm, help="launch the app (same as pylogdigitizer-app)")
        s.add_argument("project", nargs="?", default=".", help="project folder (with example_data/, dataset_profiles/)")
        s.add_argument("--port", type=int, default=8765); s.add_argument("--open", action="store_true", help="open a browser tab")
    sub.add_parser("backend", help="report tracer backend")
    s = sub.add_parser("train-segmenter", help="fine-tune the scan segmenter on your training data (needs torch + onnx)")
    s.add_argument("project", help="project folder with training_data/segmenter/")
    s.add_argument("--name", required=True, help="name of the new model (saved in models/segmenter/<name>/)")
    s.add_argument("--base", default="base", help="model to fine-tune (default: the bundled base model)")
    s.add_argument("--from-scratch", action="store_true", help="train a new model instead of fine-tuning")
    s.add_argument("--steps", type=int, default=None, help="training steps (default 300, or 3000 from scratch)")
    s = sub.add_parser("project", help="project mode: run the staged pipeline for one well (<well>.pld)")
    s.add_argument("pld", help="project file, e.g. W1.pld (created when missing)")
    s.add_argument("--scan", action="append", default=[], help="add a scan to the project (repeatable)")
    s.add_argument("--curves", help="JSON file with the confirmed curve map (list of curves)")
    s.add_argument("--proposal", help="write the curve map proposed by the rules to this JSON file (edit it, then pass it with --curves)")
    s.add_argument("--confirm", action="store_true", help="confirm the proposed curve map as it is")
    s.add_argument("--stages", help="comma-separated stages to run, e.g. A,A2,B (default: all)")
    s.add_argument("--redo", action="store_true", help="run finished items again")
    s.add_argument("--status", action="store_true", help="only show the stage status")
    s = sub.add_parser("batch", help="digitize every scan of a folder, one well at a time (one <well>.pld each, for pylogdigitizer-editor)")
    s.add_argument("scan_folder", help="folder with the TIF, TIFF or PDF scans (one scan per well, the file name is the well)")
    s.add_argument("--wells", nargs="+", help="only these wells (file names without the suffix)")
    s.add_argument("--out", help="folder for the projects and LAS files (default: <scan-folder>/digitized)")
    s.add_argument("--redo", action="store_true", help="digitize wells that are already done again")
    s.add_argument("--recursive", action="store_true", help="also look in sub-folders")
    a = ap.parse_args(argv)
    if a.cmd == "info":
        if a.path.lower().endswith(".las"):
            from pylogdigitizer.las_export import curves_summary
            print(json.dumps(curves_summary(a.path), indent=2))
        else:
            from pylogdigitizer.scan_io import read_info
            print(read_info(a.path))
    elif a.cmd == "preview":
        from pylogdigitizer.scan_io import load_scan, downsample, save_png
        print(save_png(downsample(load_scan(a.path), a.factor), a.out))
    elif a.cmd in ("editor", "serve"):
        from pylogdigitizer.web_editor import serve
        serve(a.project, a.port, a.open)
    elif a.cmd == "train-segmenter":
        from pylogdigitizer.seg_models.train import train_model
        say = lambda i, n, msg: print(msg, flush=True)
        print(json.dumps(train_model(a.project, a.name, base=a.base, from_scratch=a.from_scratch, steps=a.steps, progress=say), indent=1))
    elif a.cmd == "project":
        from pylogdigitizer.project import Project
        with Project(a.pld) as P:
            for sc in a.scan:
                P.add_scan(sc)
            if a.curves:
                with open(a.curves, encoding="utf-8") as f:
                    P.set_curve_map(json.load(f))
            if a.confirm:
                P.confirm_curve_map()
            if not a.status:
                P.run(a.stages.split(",") if a.stages else None, redo=a.redo)
            if a.proposal:
                with open(a.proposal, "w", encoding="utf-8") as f:
                    json.dump(P.proposed_curve_map(), f, indent=1)
            print(json.dumps(P.status(), indent=1))
    elif a.cmd == "batch":
        from pylogdigitizer.project.batch_wells import batch_digitize
        return 1 if batch_digitize(a.scan_folder, a.out, a.wells, a.redo, a.recursive)["failed"] else 0
    elif a.cmd == "backend":
        from pylogdigitizer.curve_tracing import backend
        print(backend())
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
