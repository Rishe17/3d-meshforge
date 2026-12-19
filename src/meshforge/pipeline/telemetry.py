"""Shared telemetry helpers for pipeline stages."""

from __future__ import annotations

from collections.abc import Callable
from typing import Optional

import psutil

ProgressCallback = Callable[[str, float, float], None]

_PROCESS = psutil.Process()


def current_ram_mb() -> float:
    """Return current process RSS memory usage in MiB."""
    return round(_PROCESS.memory_info().rss / (1024 * 1024), 2)


def emit_progress(
    progress_cb: Optional[ProgressCallback],
    stage: str,
    pct: float,
) -> float:
    """Emit a progress callback if provided and return current RAM in MiB."""
    ram_mb = current_ram_mb()
    if progress_cb is not None:
        progress_cb(stage, round(max(0.0, min(100.0, pct)), 1), ram_mb)
    return ram_mb
