"""Health checks -- model status, memory, disk, latency, error rate."""

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class HealthStatus:
    """Aggregated health status."""

    status: str  # healthy, degraded, unhealthy
    checks: Dict[str, bool] = field(default_factory=dict)
    details: Dict[str, str] = field(default_factory=dict)
    timestamp: float = 0.0

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = time.time()


def check_memory_usage(threshold_percent: float = 90.0) -> bool:
    """Check that memory usage is below threshold."""
    try:
        import shutil

        total, used, free = shutil.disk_usage("/")
        # Use a rough process memory estimate from /proc if available
        if os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo") as f:
                lines = f.readlines()
            meminfo = {}
            for line in lines:
                parts = line.split(":")
                if len(parts) == 2:
                    key = parts[0].strip()
                    val = parts[1].strip().split()[0]
                    meminfo[key] = int(val)
            total_mem = meminfo.get("MemTotal", 1)
            avail = meminfo.get("MemAvailable", total_mem)
            used_pct = (1 - avail / total_mem) * 100
            return used_pct < threshold_percent
        return True
    except Exception:
        return True


def check_disk_space(path: str = "/", min_free_gb: float = 1.0) -> bool:
    """Check that sufficient disk space is available."""
    try:
        import shutil

        total, used, free = shutil.disk_usage(path)
        free_gb = free / (1024**3)
        return free_gb >= min_free_gb
    except Exception:
        return True


class LatencyTracker:
    """Track inference latency percentiles."""

    def __init__(self, window_size: int = 1000):
        self._latencies: List[float] = []
        self._window_size = window_size

    def record(self, latency_ms: float) -> None:
        self._latencies.append(latency_ms)
        if len(self._latencies) > self._window_size:
            self._latencies = self._latencies[-self._window_size:]

    def percentile(self, p: float) -> float:
        """Compute the p-th percentile (0-100)."""
        if not self._latencies:
            return 0.0
        sorted_vals = sorted(self._latencies)
        idx = int(len(sorted_vals) * p / 100)
        idx = min(idx, len(sorted_vals) - 1)
        return sorted_vals[idx]

    @property
    def p50(self) -> float:
        return self.percentile(50)

    @property
    def p95(self) -> float:
        return self.percentile(95)

    @property
    def p99(self) -> float:
        return self.percentile(99)

    @property
    def count(self) -> int:
        return len(self._latencies)


class ErrorRateTracker:
    """Track error rate over a rolling window."""

    def __init__(self, window_size: int = 1000):
        self._results: List[bool] = []  # True = success, False = error
        self._window_size = window_size

    def record(self, success: bool) -> None:
        self._results.append(success)
        if len(self._results) > self._window_size:
            self._results = self._results[-self._window_size:]

    @property
    def error_rate(self) -> float:
        if not self._results:
            return 0.0
        errors = sum(1 for r in self._results if not r)
        return errors / len(self._results)

    @property
    def total(self) -> int:
        return len(self._results)


class HealthChecker:
    """Runs all health checks and produces an aggregated status."""

    def __init__(
        self,
        latency_tracker: Optional[LatencyTracker] = None,
        error_tracker: Optional[ErrorRateTracker] = None,
        model_loaded_fn: Optional[Callable[[], bool]] = None,
    ):
        self._latency = latency_tracker or LatencyTracker()
        self._errors = error_tracker or ErrorRateTracker()
        self._model_loaded_fn = model_loaded_fn

    def run_checks(self) -> HealthStatus:
        """Run all health checks and return aggregated status."""
        checks: Dict[str, bool] = {}
        details: Dict[str, str] = {}

        # Model loaded
        if self._model_loaded_fn:
            checks["model_loaded"] = self._model_loaded_fn()
        else:
            checks["model_loaded"] = True

        # Memory
        checks["memory_ok"] = check_memory_usage()

        # Disk
        checks["disk_ok"] = check_disk_space()

        # Error rate
        err_rate = self._errors.error_rate
        checks["error_rate_ok"] = err_rate < 0.1
        details["error_rate"] = f"{err_rate:.4f}"

        # Latency
        details["latency_p50_ms"] = f"{self._latency.p50:.2f}"
        details["latency_p95_ms"] = f"{self._latency.p95:.2f}"
        details["latency_p99_ms"] = f"{self._latency.p99:.2f}"
        checks["latency_ok"] = self._latency.p99 < 30000  # 30s max

        # Aggregate
        all_ok = all(checks.values())
        critical_ok = checks.get("model_loaded", True) and checks.get("error_rate_ok", True)

        if all_ok:
            status = "healthy"
        elif critical_ok:
            status = "degraded"
        else:
            status = "unhealthy"

        return HealthStatus(status=status, checks=checks, details=details)
