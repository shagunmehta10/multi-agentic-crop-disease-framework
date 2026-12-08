"""Low-overhead process and container memory telemetry for small deployments.

Uses psutil (BSD-3-Clause, open source) plus cgroup v2/v1 counters when present.
No external monitoring service or paid API is required.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import psutil

CGROUP_FILES = (
    (Path("/sys/fs/cgroup/memory.current"), Path("/sys/fs/cgroup/memory.max")),
    (Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"), Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")),
)


def _read_int(path: Path) -> int | None:
    try:
        value = path.read_text(encoding="ascii").strip()
        if value == "max":
            return None
        number = int(value)
        return number if number > 0 else None
    except (OSError, ValueError):
        return None


def memory_status() -> dict[str, Any]:
    process = psutil.Process()
    rss = process.memory_info().rss
    container_used = container_limit = None
    for used_path, limit_path in CGROUP_FILES:
        used = _read_int(used_path)
        limit = _read_int(limit_path)
        if used is not None:
            container_used, container_limit = used, limit
            break
    if container_limit:
        percent = round(container_used * 100 / container_limit, 1)
        source = "container_cgroup"
    else:
        percent = round(rss * 100 / psutil.virtual_memory().total, 2)
        source = "process_vs_host"
    return {
        "process_rss_mb": round(rss / (1024 * 1024), 1),
        "container_used_mb": round(container_used / (1024 * 1024), 1) if container_used else None,
        "container_limit_mb": round(container_limit / (1024 * 1024), 1) if container_limit else None,
        "container_memory_percent": percent,
        "memory_source": source,
    }


def memory_budget_exceeded(max_percent: float = 82.0) -> bool:
    status = memory_status()
    return status["memory_source"] == "container_cgroup" and status["container_memory_percent"] >= max_percent
