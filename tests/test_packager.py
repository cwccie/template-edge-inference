"""Tests for model packager."""

import tempfile
from pathlib import Path

from template_edge_inference.models.packager import load_manifest, package_model


def test_package_model():
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a fake model file
        model_file = Path(tmpdir) / "model.onnx"
        model_file.write_bytes(b"fake-model-content")

        output_dir = Path(tmpdir) / "packages"
        manifest = package_model(
            model_path=str(model_file),
            name="test-model",
            version="1.0.0",
            model_format="onnx",
            output_dir=str(output_dir),
        )

        assert manifest.name == "test-model"
        assert manifest.version == "1.0.0"
        assert manifest.sha256 != ""
        assert manifest.size_bytes > 0

        pkg_dir = output_dir / "test-model-1.0.0"
        assert (pkg_dir / "config.json").exists()
        assert (pkg_dir / "checksums.sha256").exists()
        assert (pkg_dir / "model.onnx").exists()


def test_load_manifest():
    with tempfile.TemporaryDirectory() as tmpdir:
        model_file = Path(tmpdir) / "model.gguf"
        model_file.write_bytes(b"fake")

        output_dir = Path(tmpdir) / "packages"
        package_model(
            model_path=str(model_file),
            name="m",
            version="2.0.0",
            model_format="gguf",
            output_dir=str(output_dir),
        )

        manifest = load_manifest(str(output_dir / "m-2.0.0"))
        assert manifest.name == "m"
        assert manifest.version == "2.0.0"
