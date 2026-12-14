# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""well_index: the .pld projects of a folder with a small summary of each (name, curves, reviewed), read cheaply.

Only a few small values are read, read-only, never the curve data. Folders and files that are links are skipped, so a scan of a
large folder stays cheap. A summary is remembered until its file changes.
"""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

from pylogdigitizer.project.store import FORMAT, SUFFIX

SKIP_DIRS = {"edited_las", "__pycache__", "node_modules"}
MAX_DEPTH = 12


def find_project_files(root: Path) -> list[Path]:
    """Every .pld under root (sub-folders too); hidden folders, cache folders and links are skipped."""
    out: list[Path] = []
    stack = [(Path(root), 0)]
    while stack:
        folder, depth = stack.pop()
        try:
            with os.scandir(folder) as it:
                for e in it:
                    if e.is_symlink() or e.name.startswith("."):
                        continue
                    if e.is_dir():
                        if depth < MAX_DEPTH and e.name not in SKIP_DIRS and not e.name.endswith("_cache"):
                            stack.append((Path(e.path), depth + 1))
                    elif e.name.lower().endswith(SUFFIX) and e.is_file():
                        out.append(Path(e.path))
        except OSError:
            continue
    return sorted(out, key=lambda p: str(p).lower())


def _stamp(p: Path) -> tuple:
    st = p.stat()
    try:
        w = Path(str(p) + "-wal").stat()
        return (st.st_mtime_ns, st.st_size, w.st_mtime_ns, w.st_size)
    except OSError:
        return (st.st_mtime_ns, st.st_size, 0, 0)


def read_summary(p: Path) -> dict:
    """name, number of curves with a stored trace, how many of them are reviewed, number of edits. Read-only, small queries."""
    db = sqlite3.connect(p.resolve().as_uri() + "?mode=ro", uri=True, timeout=5)
    try:
        meta = lambda k: (lambda r: None if r is None else json.loads(r[0]))(db.execute("SELECT value FROM meta WHERE key=?", (k,)).fetchone())
        if meta("format") != FORMAT:
            raise ValueError("not a project")
        ids = [r[0] for r in db.execute("SELECT c.id FROM curves c WHERE EXISTS (SELECT 1 FROM arrays a WHERE a.name = 'B/' || c.id || '/depth')")]
        rv = set(meta("nb_reviewed") or []) & set(ids)
        edits = db.execute("SELECT COUNT(*) FROM anchors WHERE deleted=0").fetchone()[0]
        return dict(name=meta("well") or p.stem, curves=len(ids), reviewed=len(rv), edits=int(edits))
    finally:
        db.close()


class WellIndex:
    """The wells of one folder. Ids are the project file's path relative to the folder (the page never sends a path)."""

    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()
        self.files: dict[str, Path] = {}
        self._memo: dict[str, tuple] = {}

    def rel(self, p: Path) -> str:
        return p.relative_to(self.root).as_posix()

    def refresh(self) -> None:
        self.files = {self.rel(p): p for p in find_project_files(self.root)}
        self._memo = {k: v for k, v in self._memo.items() if k in self.files}

    def forget(self, wid: str) -> None:
        self._memo.pop(wid, None)

    def path_of(self, wid: str) -> Path:
        if wid not in self.files:
            self.refresh()
        if wid not in self.files:
            raise KeyError(wid)
        return self.files[wid]

    def summary(self, wid: str) -> dict:
        p = self.files[wid]
        try:
            stamp = _stamp(p)
        except OSError:
            return dict(id=wid, name=p.stem, rel=wid, curves=0, reviewed=0, pct=0, edits=0, error="the file cannot be read")
        hit = self._memo.get(wid)
        if hit is None or hit[0] != stamp:
            try:
                s = read_summary(p)
            except (sqlite3.Error, ValueError, OSError):
                s = dict(name=p.stem, curves=0, reviewed=0, edits=0, error="not a pyLogDigitizer project file")
            hit = self._memo[wid] = (stamp, s)
        s = hit[1]
        pct = round(100 * s["reviewed"] / s["curves"]) if s["curves"] else 0
        return dict(id=wid, rel=wid, pct=pct, **s)

    def listing(self) -> list[dict]:
        self.refresh()
        return [self.summary(w) for w in self.files]
