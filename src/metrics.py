"""Process memory (Python + local Ollama) and GPU VRAM telemetry."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import Optional

import psutil


@dataclass
class MemorySnapshot:
    python_rss_mb: float
    ollama_rss_mb: float
    total_rss_mb: float
    gpu_vram_used_mb: Optional[float] = None


def get_memory_snapshot() -> MemorySnapshot:
    """Measure honest RSS RAM for both this Python process and any local Ollama processes."""
    proc = psutil.Process()
    py_mb = proc.memory_info().rss / (1024 * 1024)

    ollama_mb = 0.0
    for p in psutil.process_iter(["name", "memory_info"]):
        try:
            name = (p.info.get("name") or "").lower()
            if "ollama" in name and p.info.get("memory_info") is not None:
                ollama_mb += p.info["memory_info"].rss / (1024 * 1024)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    gpu_mb: Optional[float] = None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=2,
            text=True,
        ).strip()
        if out:
            gpu_mb = float(out.splitlines()[0].strip())
    except Exception:
        gpu_mb = None

    return MemorySnapshot(
        python_rss_mb=round(py_mb, 1),
        ollama_rss_mb=round(ollama_mb, 1),
        total_rss_mb=round(py_mb + ollama_mb, 1),
        gpu_vram_used_mb=round(gpu_mb, 1) if gpu_mb is not None else None,
    )
