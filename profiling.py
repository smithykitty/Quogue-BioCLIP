"""Runtime + memory metrics for pipeline stages.

Import and wrap any stage; the report tells you whether a nightly
drag-and-drop batch will fit on a resource-constrained target machine.

    from classification.profiling import Meter

    meter = Meter("classify")
    with meter.stage("bioclip", n_items=len(paths)):
        rows = classifier.predict(...)
    with meter.stage("rename", n_items=len(plan)):
        apply_plan(...)
    meter.report(OUTPUT_DIR / "classification")   # + prints summary

Captures per stage: wall time, CPU time, peak resident RAM, peak GPU
memory, and throughput. Stdlib only; uses torch for GPU stats and psutil
for RAM sampling when present, and falls back to /proc otherwise.
"""

import json
import os
import platform
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

try:
    import torch

    _CUDA = torch.cuda.is_available()
except Exception:  # torch missing or no driver
    torch = None
    _CUDA = False

try:
    import psutil

    _PROC = psutil.Process()
except Exception:
    psutil = None
    _PROC = None

_PAGE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
_MB = 1024 * 1024
_GB = 1024**3


def _rss_bytes() -> int | None:
    """Current resident set size, or None if unavailable."""
    if _PROC is not None:
        try:
            return _PROC.memory_info().rss
        except Exception:
            pass
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * _PAGE
    except OSError:
        return None


class _PeakSampler:
    """Background thread tracking peak RSS while a stage runs."""

    def __init__(self, interval: float) -> None:
        self.interval = interval
        self.peak = _rss_bytes() or 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def __enter__(self) -> "_PeakSampler":
        if _rss_bytes() is not None:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            rss = _rss_bytes()
            if rss and rss > self.peak:
                self.peak = rss

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1)
        rss = _rss_bytes()
        if rss and rss > self.peak:
            self.peak = rss


@dataclass
class Stage:
    name: str
    items: int
    wall_s: float
    cpu_s: float
    peak_rss_mb: float
    peak_gpu_mb: float

    @property
    def items_per_s(self) -> float:
        return self.items / self.wall_s if self.wall_s and self.items else 0.0


def _system_info() -> dict:
    info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "ram_gb": None,
        "gpu": None,
        "gpu_mem_gb": None,
    }
    total = None
    names = os.sysconf_names if hasattr(os, "sysconf_names") else {}
    if "SC_PHYS_PAGES" in names:
        try:
            total = os.sysconf("SC_PHYS_PAGES") * _PAGE
        except (ValueError, OSError):
            pass
    if total is None and psutil is not None:
        total = psutil.virtual_memory().total
    if total:
        info["ram_gb"] = round(total / _GB, 1)
    if _CUDA:
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = props.name
        info["gpu_mem_gb"] = round(props.total_memory / _GB, 1)
    return info


class Meter:
    """Collects per-stage metrics and emits a JSON + Markdown report."""

    def __init__(
        self, run_name: str = "run", *, sample_interval: float = 0.25
    ):
        self.run_name = run_name
        self.interval = sample_interval
        self.stages: list[Stage] = []
        self.system = _system_info()

    @contextmanager
    def stage(self, name: str, n_items: int = 0):
        if _CUDA:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        cpu0, t0 = time.process_time(), time.perf_counter()
        with _PeakSampler(self.interval) as sampler:
            yield
        wall = time.perf_counter() - t0
        cpu = time.process_time() - cpu0
        gpu = 0.0
        if _CUDA:
            torch.cuda.synchronize()
            gpu = torch.cuda.max_memory_allocated() / _MB
        self.stages.append(
            Stage(name, n_items, wall, cpu, sampler.peak / _MB, gpu)
        )

    def project(self, n_items: int) -> dict:
        """Extrapolate wall time for a target batch (e.g. a nightly 100).

        Time scales with the measured throughput; peak memory is treated as
        a constant ceiling (the loaded models dominate, not the batch)."""
        rate = max((s.items_per_s for s in self.stages), default=0.0)
        total_rate = sum(
            s.items / s.wall_s for s in self.stages if s.items and s.wall_s
        )
        secs = n_items / total_rate if total_rate else 0.0
        return {
            "n_items": n_items,
            "est_wall_s": round(secs, 1),
            "peak_rss_mb": round(max((s.peak_rss_mb for s in self.stages),
                                     default=0.0), 1),
            "peak_gpu_mb": round(max((s.peak_gpu_mb for s in self.stages),
                                     default=0.0), 1),
            "slowest_rate_img_s": round(rate, 2),
        }

    def as_dict(self) -> dict:
        return {
            "run": self.run_name,
            "system": self.system,
            "stages": [asdict(s) | {"items_per_s": round(s.items_per_s, 2)}
                       for s in self.stages],
        }

    def report(self, out_dir: Path, *, project_for: int = 100) -> dict:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        data = self.as_dict()
        data["projection"] = self.project(project_for)
        (out_dir / "run_metrics.json").write_text(json.dumps(data, indent=2))

        sysi = self.system
        gpu = (
            f"{sysi['gpu']} ({sysi['gpu_mem_gb']} GB)"
            if sysi["gpu"] else "none"
        )
        lines = [
            f"# Run metrics — {self.run_name}",
            "",
            f"- **Host:** {sysi['platform']}",
            f"- **CPU/RAM:** {sysi['cpu_count']} cores / {sysi['ram_gb']} GB",
            f"- **GPU:** {gpu}",
            "",
            "| stage | items | wall s | cpu s | img/s "
            "| peak RAM MB | peak GPU MB |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for s in self.stages:
            lines.append(
                f"| {s.name} | {s.items} | {s.wall_s:.1f} | {s.cpu_s:.1f} | "
                f"{s.items_per_s:.2f} | {s.peak_rss_mb:.0f} | "
                f"{s.peak_gpu_mb:.0f} |"
            )
        p = data["projection"]
        lines += [
            "",
            f"**Projected {p['n_items']} images:** "
            f"~{p['est_wall_s']:.0f}s wall, "
            f"peak RAM ~{p['peak_rss_mb']:.0f} MB, "
            f"peak GPU ~{p['peak_gpu_mb']:.0f} MB.",
            "",
        ]
        md = "\n".join(lines)
        (out_dir / "run_metrics.md").write_text(md, encoding="utf-8")
        print(md)
        return data
