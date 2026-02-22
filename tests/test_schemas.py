"""Tests for API schemas."""

from template_edge_inference.api.schemas import (
    ErrorResponse,
    HealthResponse,
    PredictRequest,
    PredictResponse,
)


def test_predict_request():
    req = PredictRequest(inputs=[1, 2, 3], model_name="test")
    assert req.inputs == [1, 2, 3]
    assert req.model_name == "test"
    assert req.parameters == {}


def test_predict_response():
    resp = PredictResponse(
        output={"label": "cat"},
        model_name="classifier",
        model_version="1.0.0",
        latency_ms=5.2,
    )
    data = resp.model_dump()
    assert data["model_name"] == "classifier"
    assert data["cached"] is False


def test_health_response():
    resp = HealthResponse(status="healthy", checks={"model": True}, uptime_seconds=100.0)
    assert resp.status == "healthy"


def test_error_response():
    resp = ErrorResponse(error="not found", status_code=404)
    assert resp.status_code == 404
