# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 Larry Syu-Heng Lai
"""jobs: run long tasks in background threads and report ``Stage k/K · n / N (xx%)`` progress with cancellation."""
from __future__ import annotations
import threading, time, traceback, uuid
from dataclasses import dataclass, field


class JobCancelled(Exception):
    """Raised inside ``Job.progress`` when the user cancels a running job."""


@dataclass
class Job:
    id: str
    title: str
    n: int = 0
    N: int = 1
    message: str = ""
    stage: int = 1
    stages: int = 1
    stage_name: str = ""
    state: str = "running"          # running | done | cancelled | error
    result: object = None
    error: str | None = None
    t0: float = field(default_factory=time.time)
    t1: float | None = None
    _freed: float = field(default_factory=time.time, repr=False)
    _cancelled: threading.Event = field(default_factory=threading.Event, repr=False)

    def cancel(self) -> None:
        self._cancelled.set()

    def is_cancelled(self) -> bool:
        return self._cancelled.is_set()

    def progress(self, n: int, N: int | None = None, message: str | None = None, *,
                 stage: int | None = None, stages: int | None = None, stage_name: str | None = None) -> None:
        if self._cancelled.is_set():
            raise JobCancelled("cancelled")
        if int(n) != self.n and time.time() - self._freed > 2.0:        # between steps: give freed memory back (peaks do not pile up)
            from pylogdigitizer.memory_release import release_memory
            release_memory(); self._freed = time.time()
        self.n = int(n)
        if N is not None:
            self.N = max(1, int(N))
        if message is not None:
            self.message = message
        if stage is not None:
            self.stage = max(1, int(stage))
        if stages is not None:
            self.stages = max(1, int(stages))
        if stage_name is not None:
            self.stage_name = stage_name

    def as_dict(self) -> dict:
        pct = 100 if self.state == "done" else int(round(100 * min(self.n, self.N) / self.N))
        return dict(id=self.id, title=self.title, n=self.n, N=self.N, pct=pct, message=self.message,
                    stage=self.stage, stages=self.stages, stage_name=self.stage_name,
                    cancelled=self._cancelled.is_set(), state=self.state, error=self.error, result=self.result,
                    seconds=round((self.t1 or time.time()) - self.t0, 1))


class JobRunner:
    """``submit(title, fn)`` runs ``fn(job)`` in a daemon thread; ``fn`` calls ``job.progress(n, N, msg)``
    and returns a JSON-able result. Exceptions become ``state='error'`` with a one-line message
    (``error_types`` are shown without a traceback); cancellation becomes ``state='cancelled'``."""

    def __init__(self, keep: int = 50, error_types: tuple = ()):
        self.jobs: dict[str, Job] = {}; self.keep = keep; self.error_types = error_types
        self._lock = threading.Lock()

    def submit(self, title: str, fn, sync: bool = False) -> Job:
        job = Job(uuid.uuid4().hex[:10], title)
        with self._lock:
            self.jobs[job.id] = job
            for k in list(self.jobs)[:-self.keep]:
                if self.jobs[k].state != "running":
                    self.jobs.pop(k)

        def body():
            try:
                job.result = fn(job)
                if job.is_cancelled():
                    job.state = "cancelled"; job.message = "cancelled"
                else:
                    job.n = job.N; job.state = "done"
            except JobCancelled:
                job.state = "cancelled"; job.error = None; job.message = "cancelled"
            except Exception as ex:          # reported to the page, never crashes the server
                job.error = f"{type(ex).__name__}: {ex}"; job.state = "error"
                if not isinstance(ex, self.error_types):
                    traceback.print_exc()
            finally:
                job.t1 = time.time()
                from pylogdigitizer.memory_release import release_memory
                release_memory()
        if sync:
            body()
        else:
            threading.Thread(target=body, daemon=True, name=f"job-{job.id}").start()
        return job

    def get(self, jid: str) -> Job | None:
        return self.jobs.get(jid)

    def cancel(self, jid: str) -> Job | None:
        j = self.jobs.get(jid)
        if j is not None and j.state == "running":
            j.cancel()
        return j

    def wait(self, jid: str, timeout: float = 600.0) -> Job:
        """Block until the job ends (tests / headless use)."""
        t = time.time()
        while self.jobs[jid].state == "running":
            if time.time() - t > timeout:
                raise TimeoutError(jid)
            time.sleep(0.05)
        return self.jobs[jid]
