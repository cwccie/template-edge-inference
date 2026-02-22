"""Tests for model loader."""

import tempfile
from pathlib import Path

import pytest

from template_edge_inference.models.loader import ModelHandle, detect_format, load_model


def test_detect_format_gguf():
    assert detect_format("model.gguf") == "gguf"


def test_detect_format_onnx():
    assert detect_format("model.onnx") == "onnx"


def test_detect_format_custom():
    assert detect_format("model.bin") == "custom"


def test_load_model():
    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
        f.write(b"fake-onnx-data")
        path = f.name

    handle = load_model(path, name="test", version="1.0.0")
    assert handle.name == "test"
    assert handle.format == "onnx"
    assert handle.loaded is True

    Path(path).unlink()


def test_load_model_not_found():
    with pytest.raises(FileNotFoundError):
        load_model("/nonexistent/model.onnx")


def test_model_handle_predict():
    handle = ModelHandle(name="t", version="1.0", format="custom", metadata={})
    result = handle.predict([1, 2, 3])
    assert isinstance(result, list)
    assert len(result) == 3
