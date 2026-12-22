"""Which device does the work, and how busy is it: "GPU 91% · 3.4/6.0 GB" or "CPU 45%".

The GPU figures come from `nvidia-smi` (installed with the NVIDIA driver, so there is no extra package) and the CPU
figure from /proc/stat. Whatever cannot be read is left out; nothing here can stop a transcription.
"""
from __future__ import annotations

import os
import subprocess
import time
from typing import Callable

QUERY_TIMEOUT_SECONDS = 2.0


def _nvidia_smi(fields: str, index: int) -> list[str] | None:
    """One comma-separated line of `nvidia-smi --query-gpu=<fields>` for GPU `index`, as a list; None if unavailable."""
    try:
        done = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits", "-i", str(index)],
            capture_output=True, text=True, timeout=QUERY_TIMEOUT_SECONDS, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0 or not done.stdout.strip():
        return None
    return [part.strip() for part in done.stdout.strip().splitlines()[0].split(",")]


def _is_gpu(device: str | None) -> bool:
    return str(device or "").lower().startswith("cuda")


def gpu_memory_mb(index: int = 0, query: Callable = _nvidia_smi) -> tuple[float, float] | None:
    """(used, total) memory of GPU `index` in MB, or None when nvidia-smi cannot tell."""
    info = query("memory.used,memory.total", index)
    try:
        return float(info[0]), float(info[1])
    except (TypeError, ValueError, IndexError):
        return None


def describe_device(device: str | None, index: int = 0, query: Callable = _nvidia_smi) -> str:
    """Short device name for the start-up line: 'GPU 0 (NVIDIA GeForce RTX 3050, 4.0 GB)' or 'CPU (8 cores)'."""
    if not _is_gpu(device):
        cores = os.cpu_count() or 0
        return f"CPU ({cores} core{'s' if cores != 1 else ''})" if cores else "CPU"
    info = query("name,memory.total", index)
    if info and len(info) >= 2:
        try:
            return f"GPU {index} ({info[0]}, {float(info[1]) / 1024:.1f} GB)"
        except ValueError:
            pass
    return f"GPU {index}"


def read_cpu_times(path: str = "/proc/stat") -> tuple[float, float] | None:
    """(busy, total) CPU time counters of the whole machine, or None where /proc/stat is not available."""
    try:
        with open(path, encoding="ascii") as handle:
            fields = [float(value) for value in handle.readline().split()[1:]]
    except (OSError, ValueError):
        return None
    if len(fields) < 4:
        return None
    total = sum(fields[:8])
    idle = fields[3] + (fields[4] if len(fields) > 4 else 0.0)  # idle + iowait
    return total - idle, total


class ResourceMonitor:
    """`status()` returns one short text with the load of the device in use. Cheap to call: values are cached 1 s."""

    def __init__(self, device: str | None, index: int = 0, query: Callable = _nvidia_smi,
                 cpu_times: Callable = read_cpu_times, clock: Callable[[], float] = time.monotonic):
        self._gpu = _is_gpu(device)
        self._index = index
        self._query, self._cpu_times, self._clock = query, cpu_times, clock
        self._cached_at = -1e9
        self._text = ""
        self._previous_cpu = cpu_times() if not self._gpu else None

    def status(self) -> str:
        now = self._clock()
        if now - self._cached_at >= 1.0:
            self._text = self._gpu_text() if self._gpu else self._cpu_text()
            self._cached_at = now
        return self._text

    def _gpu_text(self) -> str:
        info = self._query("utilization.gpu,memory.used,memory.total", self._index)
        try:
            util, used, total = float(info[0]), float(info[1]), float(info[2])
        except (TypeError, ValueError, IndexError):
            return "GPU"
        return f"GPU {util:.0f}% · {used / 1024:.1f}/{total / 1024:.1f} GB"

    def _cpu_text(self) -> str:
        current = self._cpu_times()
        previous, self._previous_cpu = self._previous_cpu, current
        if current is None or previous is None or current[1] <= previous[1]:
            return "CPU"
        return f"CPU {100.0 * (current[0] - previous[0]) / (current[1] - previous[1]):.0f}%"
