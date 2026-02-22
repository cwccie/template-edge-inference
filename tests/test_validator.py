"""Tests for model validator."""

import tempfile
from pathlib import Path

from template_edge_inference.models.packager import package_model
from template_edge_inference.models.validator import (
    validate_checksum,
    validate_format,
    validate_package,
)


def test_validate_checksum():
    with tempfile.NamedTemporaryFile(delete=False) as f:
        f.write(b"test-content")
        path = f.name

    import hashlib

    expected = hashlib.sha256(b"test-content").hexdigest()
    assert validate_checksum(path, expected) is True
    assert validate_checksum(path, "wrong") is False
    Path(path).unlink()


def test_validate_format():
    assert validate_format("model.onnx", "onnx") is True
    assert validate_format("model.gguf", "gguf") is True
    assert validate_format("model.onnx", "gguf") is False
    assert validate_format("model.bin", "custom") is True


def test_validate_package_full():
    with tempfile.TemporaryDirectory() as tmpdir:
        model_file = Path(tmpdir) / "model.onnx"
        model_file.write_bytes(b"test-model-data")

        output_dir = Path(tmpdir) / "packages"
        package_model(
            model_path=str(model_file),
            name="val-test",
            version="1.0.0",
            model_format="onnx",
            output_dir=str(output_dir),
        )

        result = validate_package(str(output_dir / "val-test-1.0.0"))
        assert result.valid is True
        assert len(result.checks_passed) >= 3


def test_validate_package_missing_config():
    with tempfile.TemporaryDirectory() as tmpdir:
        result = validate_package(tmpdir)
        assert result.valid is False
        assert "config.json missing" in result.checks_failed
