"""In-memory async job registry with WebSocket telemetry broadcast."""

from __future__ import annotations

import asyncio
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional


@dataclass
class JobRecord:
    job_id: str
    job_type: str
    output_dir: Path
    status: str = "queued"
    stage: str = "queued"
    pct: float = 0.0
    ram_mb: float = 0.0
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def available_files(self) -> list[str]:
        if not self.output_dir.exists():
            return []
        return sorted(p.name for p in self.output_dir.iterdir() if p.is_file())

    def to_dict(self) -> dict[str, Any]:
        files = self.available_files()
        return {
            "job_id": self.job_id,
            "type": self.job_type,
            "status": self.status,
            "stage": self.stage,
            "pct": self.pct,
            "ram_mb": self.ram_mb,
            "result": self.result,
            "error": self.error,
            "files": files,
            "download_urls": {
                name: f"/api/jobs/{self.job_id}/files/{name}" for name in files
            },
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class JobManager:
    """Manage background 3D jobs and thread-safe telemetry subscribers."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._jobs: dict[str, JobRecord] = {}
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]]] = {}

    def create_job(self, job_type: str) -> JobRecord:
        job_id = uuid.uuid4().hex[:12]
        out_dir = self.base_dir / job_id / "output"
        out_dir.mkdir(parents=True, exist_ok=True)
        rec = JobRecord(job_id=job_id, job_type=job_type, output_dir=out_dir)
        with self._lock:
            self._jobs[job_id] = rec
            self._subscribers[job_id] = []
        return rec

    def input_dir(self, job_id: str) -> Path:
        path = self.base_dir / job_id / "input"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def get(self, job_id: str) -> Optional[JobRecord]:
        with self._lock:
            return self._jobs.get(job_id)

    def subscribe(self, job_id: str, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        with self._lock:
            self._subscribers.setdefault(job_id, []).append((loop, queue))
        return queue

    def unsubscribe(self, job_id: str, queue: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            subs = self._subscribers.get(job_id, [])
            self._subscribers[job_id] = [(lp, q) for (lp, q) in subs if q is not queue]

    def _broadcast(self, job_id: str, payload: dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subscribers.get(job_id, []))
        for loop, queue in subs:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, payload)
            except RuntimeError:
                pass

    def update_progress(self, job_id: str, stage: str, pct: float, ram_mb: float) -> None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return
            rec.status = "running"
            rec.stage = stage
            rec.pct = round(float(pct), 1)
            rec.ram_mb = round(float(ram_mb), 2)
            rec.updated_at = time.time()
            payload = {
                "job_id": job_id,
                "status": rec.status,
                "stage": rec.stage,
                "pct": rec.pct,
                "ram_mb": rec.ram_mb,
            }
        self._broadcast(job_id, payload)

    def complete(self, job_id: str, result: dict[str, Any]) -> None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return
            rec.status = "completed"
            rec.stage = "completed"
            rec.pct = 100.0
            rec.ram_mb = float(result.get("peak_ram_mb", rec.ram_mb))
            rec.result = result
            rec.updated_at = time.time()
            payload = rec.to_dict()
        self._broadcast(job_id, payload)

    def fail(self, job_id: str, error: str) -> None:
        with self._lock:
            rec = self._jobs.get(job_id)
            if rec is None:
                return
            rec.status = "failed"
            rec.stage = "failed"
            rec.error = error
            rec.updated_at = time.time()
            payload = rec.to_dict()
        self._broadcast(job_id, payload)

    def run_in_background(
        self,
        job_id: str,
        fn: Callable[[Callable[[str, float, float], None]], dict[str, Any]],
    ) -> None:
        def _runner() -> None:
            def _cb(stage: str, pct: float, ram_mb: float) -> None:
                self.update_progress(job_id, stage, pct, ram_mb)

            try:
                _cb("starting", 0.0, 0.0)
                result = fn(_cb)
                self.complete(job_id, result)
            except Exception as exc:
                self.fail(job_id, str(exc))

        thread = threading.Thread(target=_runner, name=f"meshforge-job-{job_id}", daemon=True)
        thread.start()
