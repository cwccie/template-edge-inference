"""Tests for inference engine."""

import tempfile
from pathlib import Path

import pytest

from template_edge_inference.inference.engine import InferenceEngine


def _make_model_file(tmpdir, name="model.onnx"):
    p = Path(tmpdir) / name
    p.write_bytes(b"fake-model")
    return str(p)


def test_load_and_predict():
    with tempfile.TemporaryDirectory() as tmpdir:
        engine = InferenceEngine()
        path = _make_model_file(tmpdir)
        engine.load(path, name="test", version="1.0.0")
        result = engine.predict([1, 2, 3])
        assert result.model_name == "test"
        assert result.latency_ms >= 0


def test_batch_predict():
    with tempfile.TemporaryDirectory() as tmpdir:
        engine = InferenceEngine()
        path = _make_model_file(tmpdir)
        engine.load(path, name="test", version="1.0.0")
        results = engine.batch_predict([[1], [2], [3]])
        assert len(results) == 3


def test_no_model_raises():
    engine = InferenceEngine()
    with pytest.raises(RuntimeError):
        engine.predict("hello")


def test_unload():
    with tempfile.TemporaryDirectory() as tmpdir:
        engine = InferenceEngine()
        path = _make_model_file(tmpdir)
        engine.load(path, name="test", version="1.0.0")
        assert engine.unload("test", "1.0.0") is True
        assert engine.unload("test", "1.0.0") is False


def test_engine_stats():
    with tempfile.TemporaryDirectory() as tmpdir:
        engine = InferenceEngine()
        path = _make_model_file(tmpdir)
        engine.load(path, name="s", version="1.0.0")
        engine.predict("x")
        engine.predict("y")
        stats = engine.stats
        assert stats["total_requests"] == 2
        assert stats["loaded_models"] == 1
