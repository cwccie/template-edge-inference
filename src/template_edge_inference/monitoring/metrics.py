"""Metrics collector -- requests/sec, latency histogram, Prometheus-compatible output."""

import logging
import time
from dataclasses import dataclass
from typing import Dict, List

logger = logging.getLogger(__name__)


@dataclass
class MetricsBucket:
    """Histogram bucket for latency tracking."""

    le: float  # upper bound in ms
    count: int = 0


class MetricsCollector:
    """Collects and exposes operational metrics in Prometheus text format.

    Tracks:
      - requests_total (counter)
      - request_latency_ms (histogram)
      - model_info (gauge with labels)
      - uptime_seconds (gauge)
      - cache_hits_total / cache_misses_total (counter)
    """

    LATENCY_BUCKETS = [1, 5, 10, 25, 50, 100, 250, 500, 1000, 5000, 10000]

    def __init__(self):
        self._start_time = time.monotonic()
        self._requests_total = 0
        self._latency_sum = 0.0
        self._latency_buckets: List[MetricsBucket] = [
            MetricsBucket(le=b) for b in self.LATENCY_BUCKETS
        ]
        self._latency_inf = 0
        self._cache_hits = 0
        self._cache_misses = 0
        self._model_name = ""
        self._model_version = ""
        self._errors_total = 0

    def record_request(self, latency_ms: float, error: bool = False) -> None:
        """Record a completed request."""
        self._requests_total += 1
        self._latency_sum += latency_ms
        if error:
            self._errors_total += 1

        for bucket in self._latency_buckets:
            if latency_ms <= bucket.le:
                bucket.count += 1
        self._latency_inf += 1

    def record_cache_hit(self) -> None:
        self._cache_hits += 1

    def record_cache_miss(self) -> None:
        self._cache_misses += 1

    def set_model_info(self, name: str, version: str) -> None:
        self._model_name = name
        self._model_version = version

    @property
    def uptime_seconds(self) -> float:
        return time.monotonic() - self._start_time

    def to_prometheus(self) -> str:
        """Render metrics in Prometheus text exposition format."""
        lines: List[str] = []

        lines.append("# HELP edge_requests_total Total inference requests.")
        lines.append("# TYPE edge_requests_total counter")
        lines.append(f"edge_requests_total {self._requests_total}")

        lines.append("# HELP edge_errors_total Total failed requests.")
        lines.append("# TYPE edge_errors_total counter")
        lines.append(f"edge_errors_total {self._errors_total}")

        lines.append("# HELP edge_request_latency_ms_bucket Latency histogram.")
        lines.append("# TYPE edge_request_latency_ms_bucket histogram")
        for bucket in self._latency_buckets:
            lines.append(
                f'edge_request_latency_ms_bucket{{le="{bucket.le}"}} {bucket.count}'
            )
        lines.append(
            f'edge_request_latency_ms_bucket{{le="+Inf"}} {self._latency_inf}'
        )
        lines.append(f"edge_request_latency_ms_sum {self._latency_sum:.2f}")
        lines.append(f"edge_request_latency_ms_count {self._requests_total}")

        lines.append("# HELP edge_uptime_seconds Server uptime.")
        lines.append("# TYPE edge_uptime_seconds gauge")
        lines.append(f"edge_uptime_seconds {self.uptime_seconds:.2f}")

        lines.append("# HELP edge_cache_hits_total Cache hits.")
        lines.append("# TYPE edge_cache_hits_total counter")
        lines.append(f"edge_cache_hits_total {self._cache_hits}")

        lines.append("# HELP edge_cache_misses_total Cache misses.")
        lines.append("# TYPE edge_cache_misses_total counter")
        lines.append(f"edge_cache_misses_total {self._cache_misses}")

        if self._model_name:
            lines.append("# HELP edge_model_info Currently loaded model.")
            lines.append("# TYPE edge_model_info gauge")
            lines.append(
                f'edge_model_info{{name="{self._model_name}",'
                f'version="{self._model_version}"}} 1'
            )

        return "\n".join(lines) + "\n"

    @property
    def summary(self) -> Dict[str, float]:
        avg = (self._latency_sum / self._requests_total) if self._requests_total else 0
        cache_total = self._cache_hits + self._cache_misses
        hit_rate = self._cache_hits / cache_total if cache_total else 0
        return {
            "requests_total": self._requests_total,
            "errors_total": self._errors_total,
            "avg_latency_ms": avg,
            "uptime_seconds": self.uptime_seconds,
            "cache_hit_rate": hit_rate,
        }
