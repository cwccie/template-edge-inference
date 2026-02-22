"""Tests for health checks."""

from template_edge_inference.monitoring.health import (
    ErrorRateTracker,
    HealthChecker,
    LatencyTracker,
)


def test_latency_percentiles():
    tracker = LatencyTracker()
    for i in range(100):
        tracker.record(float(i))
    assert tracker.p50 == 50.0
    assert tracker.p95 == 95.0
    assert tracker.p99 == 99.0
    assert tracker.count == 100


def test_latency_empty():
    tracker = LatencyTracker()
    assert tracker.p50 == 0.0


def test_error_rate():
    tracker = ErrorRateTracker()
    for _ in range(9):
        tracker.record(True)
    tracker.record(False)
    assert abs(tracker.error_rate - 0.1) < 0.01


def test_health_checker_healthy():
    checker = HealthChecker(model_loaded_fn=lambda: True)
    status = checker.run_checks()
    assert status.status == "healthy"


def test_health_checker_unhealthy():
    error_tracker = ErrorRateTracker()
    for _ in range(10):
        error_tracker.record(False)  # 100% error rate
    checker = HealthChecker(
        error_tracker=error_tracker,
        model_loaded_fn=lambda: False,
    )
    status = checker.run_checks()
    assert status.status == "unhealthy"
