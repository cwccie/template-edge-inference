"""Tests for metrics collector."""

from template_edge_inference.monitoring.metrics import MetricsCollector


def test_record_requests():
    mc = MetricsCollector()
    mc.record_request(10.0)
    mc.record_request(20.0, error=True)
    summary = mc.summary
    assert summary["requests_total"] == 2
    assert summary["errors_total"] == 1
    assert summary["avg_latency_ms"] == 15.0


def test_prometheus_output():
    mc = MetricsCollector()
    mc.set_model_info("test-model", "1.0.0")
    mc.record_request(5.0)
    mc.record_cache_hit()
    mc.record_cache_miss()

    output = mc.to_prometheus()
    assert "edge_requests_total 1" in output
    assert "edge_model_info" in output
    assert "edge_cache_hits_total 1" in output
    assert "edge_cache_misses_total 1" in output
