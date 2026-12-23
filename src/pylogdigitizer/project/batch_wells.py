# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Batch: digitize every scan of a folder, one well at a time, with the project pipeline (stages A, A2, B, C, D and QC).

    pylogdigitizer batch <scan-folder> [--wells W1 W2 ...] [--out <folder>] [--redo]

One <well>.pld project (and its LAS) per scan in the output folder, ready for pylogdigitizer-editor. Only one well is
in memory at a time and everything is released before the next one; a well that fails is logged and the run goes on.
A well that is already done is skipped, unless redo is set.
"""
from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Callable

from .pipeline import Project
from .store import ProjectError, open_project

SCAN_SUFFIXES = (".tif", ".tiff", ".pdf")
DEFAULT_OUT = "digitized"
ERROR_LOG = "batch_errors.log"


def short(text: str, n: int = 160) -> str:
    """One short line of an error message: its first sentence, cut at n characters."""
    t = " ".join(str(text).split()).split(". ")[0]
    return t if len(t) <= n else t[:n - 1] + "…"


def find_scans(folder, wells: list[str] | None = None, recursive: bool = False) -> tuple[dict[str, Path], list[str]]:
    """({well name: scan file}, [asked-for wells that were not found]). The well name is the file name without its
    suffix; a second file with the same name gets the suffix added (W1_pdf). Hidden files and links are skipped."""
    folder = Path(folder).expanduser()
    files = sorted((p for p in (folder.rglob("*") if recursive else folder.glob("*"))
                   if p.suffix.lower() in SCAN_SUFFIXES and not p.is_symlink() and p.is_file()
                   and not any(part.startswith(".") for part in p.relative_to(folder).parts)),
                   key=lambda p: p.relative_to(folder).parts)   # case-sensitive path parts: same order on Windows
    found: dict[str, Path] = {}
    for p in files:
        found[p.stem if p.stem not in found else f"{p.stem}_{p.suffix[1:].lower()}"] = p
    if not wells:
        return found, []
    low = {k.lower(): k for k in found}
    pick, missing = {}, []
    for w in wells:
        k = low.get(Path(w).stem.lower()) if Path(w).suffix.lower() in SCAN_SUFFIXES else low.get(w.lower())
        if k is None:
            missing.append(w)
        else:
            pick[k] = found[k]
    return pick, missing


def is_done(pld: Path, scan: Path) -> bool:
    """True when the well's project finished the quality check for this very scan file."""
    if not pld.exists():
        return False
    try:
        with open_project(pld, create=False) as st:
            q = st.stage("QC", "well")
            sc = next((s for s in st.get_meta("scans", []) if s["path"] == str(scan.resolve())), None)
            s = scan.stat()
            return bool(q and q["status"] == "done" and sc and sc["size"] == s.st_size and sc["mtime"] == round(s.st_mtime, 1))
    except (ProjectError, OSError, KeyError):
        return False


def digitize_well(scan: Path, pld: Path, name: str, redo: bool = False, report: Callable | None = None) -> str:
    """Run the whole pipeline for one scan. Returns "" when it worked, else a one-line reason."""
    with Project(pld, well=name, progress=report or (lambda *a: None)) as P:
        P.add_scan(scan)
        P.run(["A", "A2"], redo=redo)
        if not P.curve_map_confirmed:
            if not P.proposed_curve_map():
                return "no curves were found in the header or the tracks"
            P.confirm_curve_map()
        P.run(["B", "C", "D", "QC"], redo=redo)
        for stage in ("A", "A2", "B", "C", "D", "QC"):
            for item, v in P.store.stage_items(stage).items():
                if v["status"] == "failed":
                    return f"stage {stage} {item}: {short(v['info'].get('error', 'failed'))}"
        if not P.store.stage("QC", "well"):
            return "no curve could be traced"
    return ""


def batch_digitize(folder, out=None, wells: list[str] | None = None, redo: bool = False, recursive: bool = False,
                   say: Callable[[str], None] = print) -> dict:
    """Digitize the scans of a folder one by one. Returns dict(done, skipped, failed, missing, out)."""
    scans, missing = find_scans(folder, wells, recursive)
    out = Path(out).expanduser() if out else Path(folder).expanduser() / DEFAULT_OUT
    for w in missing:
        say(f"not found in the folder: {w}")
    res = dict(done=[], skipped=[], failed={}, missing=missing, out=str(out))
    N = len(scans)
    if N == 0:
        say("no TIF, TIFF or PDF scans to do")
        return res
    out.mkdir(parents=True, exist_ok=True)
    for n, (name, scan) in enumerate(scans.items(), 1):
        tag = f"{n} / {N} ({100 * n // N}%)  {name}"
        pld = out / f"{name}.pld"
        if not redo and is_done(pld, scan):
            res["skipped"].append(name); say(f"{tag}: already done")
            continue
        t0 = time.time()
        try:
            why = digitize_well(scan, pld, name, redo, lambda stage, a, b, text="": say(f"      {stage} {short(text)}") if "failed" in text else None)
        except Exception as ex:                       # one bad well never stops the run
            why = short(f"{type(ex).__name__}: {ex}")
        gc.collect()                                   # nothing of this well stays in memory
        if why:
            res["failed"][name] = why; say(f"{tag}: FAILED, {why}")
            with open(out / ERROR_LOG, "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {name}  {scan.name}  {why}\n")
        else:
            res["done"].append(name); say(f"{tag}: done in {time.time() - t0:.0f} s")
    say(f"finished: {len(res['done'])} done, {len(res['skipped'])} already done, {len(res['failed'])} failed. Projects: {out}")
    return res
