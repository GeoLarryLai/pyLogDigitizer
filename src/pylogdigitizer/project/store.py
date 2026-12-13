# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""Per-well project store: one ``<well>.pld`` file per well.

A ``.pld`` file is a SQLite database (write-ahead log mode). Every write is its own small transaction,
so the project is saved as you go and a crash loses at most the change in progress.

What it holds
  meta      small JSON values: settings, scales, curve map, status, QC, triage
  arrays    numpy arrays (traces, depth maps, straighten transforms, masks), zlib-compressed with dtype and shape
  sections  log sections of the scans (scan file, row range, info)
  curves    curves per section (track, scale, family, ...)
  anchors   hand fixes; each anchor keeps its own settings (effect range, method, spacing)
  history   undo / redo of anchor changes
  stages    per-stage, per-item status for the resumable pipeline

Images are never copied into the store: straightened and section images are rebuilt from the scan and the
stored transforms (an optional cache folder next to the file may hold them and can be deleted any time).
"""
from __future__ import annotations

import contextlib
import json
import sqlite3
import time
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

FORMAT = "pyLogDigitizer project"
SCHEMA_VERSION = 1
SUFFIX = ".pld"

ANCHOR_KINDS = ("point", "void", "wrap")        # point = hard waypoint; void = no curve here; wrap = curve is on its backup scale
ANCHOR_METHODS = ("retrace", "drag")             # re-trace on ink between anchors, or drag the line through the point
DEFAULT_SETTINGS = dict(effect_ft=1.0, method="retrace", spacing_ft=1.0)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS arrays (name TEXT PRIMARY KEY, dtype TEXT NOT NULL, shape TEXT NOT NULL,
    data BLOB NOT NULL, updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS sections (id TEXT PRIMARY KEY, scan TEXT NOT NULL, row0 INTEGER, row1 INTEGER,
    info TEXT NOT NULL DEFAULT '{}', updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS curves (id TEXT PRIMARY KEY, section TEXT NOT NULL, name TEXT NOT NULL,
    info TEXT NOT NULL DEFAULT '{}', updated REAL NOT NULL);
CREATE TABLE IF NOT EXISTS anchors (id INTEGER PRIMARY KEY AUTOINCREMENT, curve TEXT NOT NULL, kind TEXT NOT NULL,
    depth_ft REAL NOT NULL, depth_end_ft REAL, value REAL, scan_row REAL, scan_col REAL,
    settings TEXT NOT NULL, created REAL NOT NULL, modified REAL NOT NULL, deleted INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS anchors_curve ON anchors (curve, depth_ft);
CREATE TABLE IF NOT EXISTS history (id INTEGER PRIMARY KEY AUTOINCREMENT, at REAL NOT NULL, action TEXT NOT NULL,
    changes TEXT NOT NULL, undone INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS stages (stage TEXT NOT NULL, item TEXT NOT NULL, status TEXT NOT NULL,
    info TEXT NOT NULL DEFAULT '{}', updated REAL NOT NULL, PRIMARY KEY (stage, item));
"""


class ProjectError(ValueError):
    """The file is not a usable pyLogDigitizer project (wrong format, newer schema, old session file)."""


@dataclass
class Anchor:
    """One hand fix on one curve. ``settings`` belong to this anchor only (never global):
    effect_ft = range in ft each side that the change reaches, method = 'retrace' or 'drag',
    spacing_ft = spacing of the re-traced samples; a wrap mark also stores side = 'left' / 'right'."""
    id: int
    curve: str
    kind: str
    depth_ft: float
    value: float | None = None
    depth_end_ft: float | None = None
    scan_px: tuple[float, float] | None = None      # (row, col) on the scan, for audit
    settings: dict = field(default_factory=dict)
    created: float = 0.0
    modified: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def _now() -> float:
    return time.time()


def _dumps(v) -> str:
    return json.dumps(v, separators=(",", ":"), default=_json_default)


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def _check_settings(kind: str, s: dict) -> dict:
    s = dict(s)
    if s.get("method") not in ANCHOR_METHODS:
        raise ValueError(f"method must be one of {ANCHOR_METHODS}, got {s.get('method')!r}")
    if not float(s.get("effect_ft", 0)) > 0:
        raise ValueError("effect_ft must be > 0")
    if not float(s.get("spacing_ft", 0)) > 0:
        raise ValueError("spacing_ft must be > 0")
    if kind == "wrap" and s.get("side") not in ("left", "right"):
        raise ValueError("a wrap mark needs side='left' or 'right'")
    return s


def _check_old_session(path: Path) -> None:
    """0.5.0 sessions were JSON files; they are not converted (0.6.0 starts a new project per well)."""
    try:
        head = path.read_bytes()[:16]
    except OSError:
        return
    if head.startswith(b"SQLite format 3"):
        return
    if head.lstrip()[:1] in (b"{", b"[") or path.suffix.lower() == ".json":
        raise ProjectError(f"{path.name} looks like a pyLogDigitizer 0.5.0 session file. 0.6.0 uses one .pld "
                           "project per well and does not read 0.5.0 sessions: open the scan again to start a new project.")
    raise ProjectError(f"{path.name} is not a pyLogDigitizer project (.pld) file.")


class ProjectStore:
    """Open or create a ``.pld`` project. Use as a context manager or call close()."""

    def __init__(self, path, create: bool = True, well: str | None = None):
        self.path = Path(path)
        self.db = None
        exists = self.path.exists() and self.path.stat().st_size > 0
        if exists:
            _check_old_session(self.path)
        elif not create:
            raise FileNotFoundError(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, isolation_level=None, timeout=30)   # autocommit; transactions are explicit
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self._depth = 0
        if exists:
            fmt, ver = self.get_meta("format"), self.get_meta("schema", 0)
            if fmt != FORMAT:
                self.close()
                raise ProjectError(f"{self.path.name} is a SQLite file but not a pyLogDigitizer project.")
            if int(ver) > SCHEMA_VERSION:
                self.close()
                raise ProjectError(f"{self.path.name} was made by a newer pyLogDigitizer (project schema {ver}); please update.")
        else:
            self.db.executescript(_SCHEMA)
            with self.batch():
                self.put_meta("format", FORMAT)
                self.put_meta("schema", SCHEMA_VERSION)
                self.put_meta("well", well or self.path.stem)
                self.put_meta("created", _now())

    # ------------------------------------------------------------------ housekeeping
    def close(self) -> None:
        if self.db is not None:
            with contextlib.suppress(sqlite3.Error):
                self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            self.db.close()
            self.db = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    @contextlib.contextmanager
    def batch(self):
        """Group several writes into one atomic save (all or nothing)."""
        outer = self._depth == 0
        if outer:
            self.db.execute("BEGIN IMMEDIATE")
        self._depth += 1
        try:
            yield self
        except BaseException:
            self._depth -= 1
            if outer:
                self.db.execute("ROLLBACK")
            raise
        self._depth -= 1
        if outer:
            self.db.execute("COMMIT")

    @property
    def well(self) -> str:
        return self.get_meta("well", self.path.stem)

    @property
    def cache_dir(self) -> Path:
        """Optional cache of rebuilt images (safe to delete)."""
        return self.path.with_name(self.path.stem + "_cache")

    # ------------------------------------------------------------------ meta (small JSON)
    def get_meta(self, key: str, default=None):
        try:
            r = self.db.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        except sqlite3.OperationalError:
            return default
        return default if r is None else json.loads(r[0])

    def put_meta(self, key: str, value) -> None:
        self.db.execute("INSERT INTO meta (key, value, updated) VALUES (?, ?, ?) ON CONFLICT(key) DO UPDATE SET "
                        "value=excluded.value, updated=excluded.updated", (key, _dumps(value), _now()))

    def meta_keys(self) -> list[str]:
        return [r[0] for r in self.db.execute("SELECT key FROM meta ORDER BY key")]

    # ------------------------------------------------------------------ arrays
    def put_array(self, name: str, arr) -> None:
        a = np.ascontiguousarray(np.asarray(arr))
        if a.dtype == object:
            raise TypeError(f"{name}: object arrays are not stored; use put_meta for JSON values")
        self.db.execute("INSERT INTO arrays (name, dtype, shape, data, updated) VALUES (?, ?, ?, ?, ?) ON CONFLICT(name) "
                        "DO UPDATE SET dtype=excluded.dtype, shape=excluded.shape, data=excluded.data, updated=excluded.updated",
                        (name, a.dtype.str, _dumps(list(a.shape)), zlib.compress(a.tobytes(), 6), _now()))

    def get_array(self, name: str, default=None):
        r = self.db.execute("SELECT dtype, shape, data FROM arrays WHERE name=?", (name,)).fetchone()
        if r is None:
            if default is not None:
                return default
            raise KeyError(name)
        return np.frombuffer(zlib.decompress(r["data"]), dtype=np.dtype(r["dtype"])).reshape(json.loads(r["shape"])).copy()

    def has_array(self, name: str) -> bool:
        return self.db.execute("SELECT 1 FROM arrays WHERE name=?", (name,)).fetchone() is not None

    def list_arrays(self, prefix: str = "") -> list[str]:
        return [r[0] for r in self.db.execute("SELECT name FROM arrays WHERE substr(name, 1, ?) = ? ORDER BY name",
                                              (len(prefix), prefix))]

    def delete_arrays(self, prefix: str) -> int:
        return self.db.execute("DELETE FROM arrays WHERE substr(name, 1, ?) = ?", (len(prefix), prefix)).rowcount

    def array_updated(self, name: str) -> float | None:
        r = self.db.execute("SELECT updated FROM arrays WHERE name=?", (name,)).fetchone()
        return None if r is None else r[0]

    # ------------------------------------------------------------------ sections and curves
    def put_section(self, sid: str, scan: str, row0: int | None, row1: int | None, **info) -> None:
        self.db.execute("INSERT INTO sections (id, scan, row0, row1, info, updated) VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(id) "
                        "DO UPDATE SET scan=excluded.scan, row0=excluded.row0, row1=excluded.row1, info=excluded.info, "
                        "updated=excluded.updated", (sid, str(scan), row0, row1, _dumps(info), _now()))

    def update_section(self, sid: str, **info) -> None:
        s = self.section(sid)
        s["info"].update(info)
        self.put_section(sid, s["scan"], s["row0"], s["row1"], **s["info"])

    def section(self, sid: str) -> dict:
        r = self.db.execute("SELECT * FROM sections WHERE id=?", (sid,)).fetchone()
        if r is None:
            raise KeyError(sid)
        return dict(id=r["id"], scan=r["scan"], row0=r["row0"], row1=r["row1"], info=json.loads(r["info"]), updated=r["updated"])

    def list_sections(self) -> list[dict]:
        return [self.section(r[0]) for r in self.db.execute("SELECT id FROM sections ORDER BY id")]

    def put_curve(self, section: str, name: str, **info) -> str:
        cid = f"{section}/{name}"
        self.db.execute("INSERT INTO curves (id, section, name, info, updated) VALUES (?, ?, ?, ?, ?) ON CONFLICT(id) "
                        "DO UPDATE SET info=excluded.info, updated=excluded.updated", (cid, section, name, _dumps(info), _now()))
        return cid

    def curve(self, cid: str) -> dict:
        r = self.db.execute("SELECT * FROM curves WHERE id=?", (cid,)).fetchone()
        if r is None:
            raise KeyError(cid)
        return dict(id=r["id"], section=r["section"], name=r["name"], info=json.loads(r["info"]), updated=r["updated"])

    def list_curves(self, section: str | None = None) -> list[dict]:
        q = "SELECT id FROM curves" + (" WHERE section=?" if section else "") + " ORDER BY id"
        return [self.curve(r[0]) for r in self.db.execute(q, (section,) if section else ())]

    # ------------------------------------------------------------------ stage status (resumable pipeline)
    def set_stage(self, stage: str, item: str, status: str, **info) -> None:
        self.db.execute("INSERT INTO stages (stage, item, status, info, updated) VALUES (?, ?, ?, ?, ?) ON CONFLICT(stage, item) "
                        "DO UPDATE SET status=excluded.status, info=excluded.info, updated=excluded.updated",
                        (stage, item, status, _dumps(info), _now()))

    def stage(self, stage: str, item: str) -> dict | None:
        r = self.db.execute("SELECT * FROM stages WHERE stage=? AND item=?", (stage, item)).fetchone()
        return None if r is None else dict(status=r["status"], info=json.loads(r["info"]), updated=r["updated"])

    def stage_items(self, stage: str) -> dict[str, dict]:
        return {r["item"]: dict(status=r["status"], info=json.loads(r["info"]), updated=r["updated"])
                for r in self.db.execute("SELECT * FROM stages WHERE stage=? ORDER BY item", (stage,))}

    def clear_stage(self, stage: str) -> None:
        self.db.execute("DELETE FROM stages WHERE stage=?", (stage,))

    # ------------------------------------------------------------------ anchors
    def _anchor_row(self, aid: int, with_deleted: bool = False) -> dict | None:
        r = self.db.execute("SELECT * FROM anchors WHERE id=?" + ("" if with_deleted else " AND deleted=0"), (aid,)).fetchone()
        return None if r is None else dict(r)

    @staticmethod
    def _to_anchor(r: dict) -> Anchor:
        px = None if r["scan_row"] is None else (r["scan_row"], r["scan_col"])
        return Anchor(id=r["id"], curve=r["curve"], kind=r["kind"], depth_ft=r["depth_ft"], value=r["value"],
                      depth_end_ft=r["depth_end_ft"], scan_px=px, settings=json.loads(r["settings"]),
                      created=r["created"], modified=r["modified"])

    @contextlib.contextmanager
    def group(self, action: str):
        """Several anchor changes saved together as ONE undo step (e.g. an editor's fixes mirrored at once)."""
        outer = getattr(self, "_group", None) is None
        if outer:
            self._group = []
        try:
            with self.batch():
                yield self
                if outer and self._group:
                    changes, self._group = self._group, None
                    self._log(action, changes)
        finally:
            if outer:
                self._group = None

    def _log(self, action: str, changes: list) -> None:
        if getattr(self, "_group", None) is not None:
            self._group.extend(changes); return
        self.db.execute("DELETE FROM history WHERE undone=1")          # a new change drops the redo branch
        self.db.execute("INSERT INTO history (at, action, changes) VALUES (?, ?, ?)", (_now(), action, _dumps(changes)))

    def add_anchor(self, curve: str, depth_ft: float, value: float | None = None, kind: str = "point",
                   depth_end_ft: float | None = None, scan_px: tuple[float, float] | None = None, **settings) -> Anchor:
        """Add one fix. ``settings`` (effect_ft, method, spacing_ft, side, ...) are stored on this anchor only;
        missing ones start from DEFAULT_SETTINGS."""
        if kind not in ANCHOR_KINDS:
            raise ValueError(f"kind must be one of {ANCHOR_KINDS}")
        if kind == "point" and value is None:
            raise ValueError("a point anchor needs a value")
        if kind in ("void", "wrap"):
            if depth_end_ft is None:
                raise ValueError(f"a {kind} anchor covers a depth range: give depth_end_ft")
            depth_ft, depth_end_ft = sorted((float(depth_ft), float(depth_end_ft)))
        s = _check_settings(kind, {**DEFAULT_SETTINGS, **settings})
        t = _now(); row, col = scan_px if scan_px is not None else (None, None)
        with self.batch():
            cur = self.db.execute("INSERT INTO anchors (curve, kind, depth_ft, depth_end_ft, value, scan_row, scan_col, settings, "
                                  "created, modified) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                  (curve, kind, float(depth_ft), depth_end_ft, None if value is None else float(value),
                                   row, col, _dumps(s), t, t))
            new = self._anchor_row(cur.lastrowid)
            self._log("add", [dict(id=new["id"], before=None, after=new)])
        return self._to_anchor(new)

    def update_anchor(self, aid: int, **changes) -> Anchor:
        """Change one anchor: depth_ft, depth_end_ft, value, scan_px and/or any of its own settings
        (effect_ft, method, spacing_ft, side). Other anchors are never touched."""
        old = self._anchor_row(aid)
        if old is None:
            raise KeyError(aid)
        new = dict(old)
        s = json.loads(old["settings"])
        for k, v in changes.items():
            if k in ("depth_ft", "depth_end_ft", "value"):
                new[k] = None if v is None else float(v)
            elif k == "scan_px":
                new["scan_row"], new["scan_col"] = (None, None) if v is None else v
            else:
                s[k] = v
        new["settings"] = _dumps(_check_settings(old["kind"], s))
        new["modified"] = _now()
        with self.batch():
            self.db.execute("UPDATE anchors SET depth_ft=?, depth_end_ft=?, value=?, scan_row=?, scan_col=?, settings=?, modified=? "
                            "WHERE id=?", (new["depth_ft"], new["depth_end_ft"], new["value"], new["scan_row"], new["scan_col"],
                                           new["settings"], new["modified"], aid))
            self._log("update", [dict(id=aid, before=old, after=new)])
        return self._to_anchor(new)

    def delete_anchors(self, ids) -> int:
        """Delete anchors (kept in the file so undo can bring them back). One undo step for the whole call."""
        rows = [r for r in (self._anchor_row(int(i)) for i in ids) if r is not None]
        if not rows:
            return 0
        with self.batch():
            t = _now()
            for r in rows:
                self.db.execute("UPDATE anchors SET deleted=1, modified=? WHERE id=?", (t, r["id"]))
            self._log("delete", [dict(id=r["id"], before=r, after=None) for r in rows])
        return len(rows)

    def delete_anchor(self, aid: int) -> bool:
        return self.delete_anchors([aid]) == 1

    def clear_anchors(self, curve: str) -> int:
        """Delete every anchor of one curve (one undo step)."""
        return self.delete_anchors([a.id for a in self.list_anchors(curve)])

    def get_anchor(self, aid: int) -> Anchor:
        r = self._anchor_row(aid)
        if r is None:
            raise KeyError(aid)
        return self._to_anchor(r)

    def list_anchors(self, curve: str | None = None, kind: str | None = None,
                     depth_range: tuple[float, float] | None = None) -> list[Anchor]:
        q, p = "SELECT * FROM anchors WHERE deleted=0", []
        if curve is not None:
            q += " AND curve=?"; p.append(curve)
        if kind is not None:
            q += " AND kind=?"; p.append(kind)
        if depth_range is not None:
            q += " AND COALESCE(depth_end_ft, depth_ft) >= ? AND depth_ft <= ?"; p += [float(min(depth_range)), float(max(depth_range))]
        return [self._to_anchor(dict(r)) for r in self.db.execute(q + " ORDER BY curve, depth_ft, id", p)]

    def _restore(self, rec: dict | None, aid: int) -> None:
        if rec is None:
            self.db.execute("UPDATE anchors SET deleted=1 WHERE id=?", (aid,))
        else:
            self.db.execute("UPDATE anchors SET curve=?, kind=?, depth_ft=?, depth_end_ft=?, value=?, scan_row=?, scan_col=?, "
                            "settings=?, created=?, modified=?, deleted=0 WHERE id=?",
                            (rec["curve"], rec["kind"], rec["depth_ft"], rec["depth_end_ft"], rec["value"], rec["scan_row"],
                             rec["scan_col"], rec["settings"], rec["created"], rec["modified"], aid))

    def can_undo(self) -> bool:
        return self.db.execute("SELECT 1 FROM history WHERE undone=0 LIMIT 1").fetchone() is not None

    def can_redo(self) -> bool:
        return self.db.execute("SELECT 1 FROM history WHERE undone=1 LIMIT 1").fetchone() is not None

    def undo(self) -> str | None:
        """Undo the last anchor change; returns its action name (None = nothing to undo)."""
        r = self.db.execute("SELECT * FROM history WHERE undone=0 ORDER BY id DESC LIMIT 1").fetchone()
        if r is None:
            return None
        with self.batch():
            for c in reversed(json.loads(r["changes"])):
                self._restore(c["before"], c["id"])
            self.db.execute("UPDATE history SET undone=1 WHERE id=?", (r["id"],))
        return r["action"]

    def redo(self) -> str | None:
        """Redo the last undone anchor change; returns its action name (None = nothing to redo)."""
        r = self.db.execute("SELECT * FROM history WHERE undone=1 ORDER BY id ASC LIMIT 1").fetchone()
        if r is None:
            return None
        with self.batch():
            for c in json.loads(r["changes"]):
                self._restore(c["after"], c["id"])
            self.db.execute("UPDATE history SET undone=0 WHERE id=?", (r["id"],))
        return r["action"]


def open_project(path, create: bool = True, well: str | None = None) -> ProjectStore:
    """Open ``<well>.pld`` (created when missing unless create=False)."""
    p = Path(path)
    if p.suffix == "":
        p = p.with_suffix(SUFFIX)
    return ProjectStore(p, create=create, well=well)
