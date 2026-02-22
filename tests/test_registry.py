"""Tests for model registry."""

import tempfile

from template_edge_inference.models.registry import ModelInfo, ModelRegistry


def test_register_and_get():
    with tempfile.TemporaryDirectory() as tmpdir:
        reg = ModelRegistry(registry_path=tmpdir)
        info = ModelInfo(name="test-model", version="1.0.0", format="onnx", size_bytes=1024)
        reg.register(info)
        result = reg.get("test-model", "1.0.0")
        assert result is not None
        assert result.name == "test-model"
        assert result.format == "onnx"


def test_list_models():
    with tempfile.TemporaryDirectory() as tmpdir:
        reg = ModelRegistry(registry_path=tmpdir)
        reg.register(ModelInfo(name="a", version="1.0.0", format="gguf"))
        reg.register(ModelInfo(name="b", version="2.0.0", format="onnx"))
        models = reg.list_models()
        assert len(models) == 2


def test_unregister():
    with tempfile.TemporaryDirectory() as tmpdir:
        reg = ModelRegistry(registry_path=tmpdir)
        reg.register(ModelInfo(name="x", version="1.0.0", format="custom"))
        assert reg.unregister("x", "1.0.0") is True
        assert reg.get("x", "1.0.0") is None
        assert reg.unregister("x", "1.0.0") is False


def test_latest_version():
    with tempfile.TemporaryDirectory() as tmpdir:
        reg = ModelRegistry(registry_path=tmpdir)
        reg.register(ModelInfo(name="m", version="1.0.0", format="onnx"))
        reg.register(ModelInfo(name="m", version="2.0.0", format="onnx"))
        latest = reg.latest_version("m")
        assert latest is not None
        assert latest.version == "2.0.0"


def test_persistence():
    with tempfile.TemporaryDirectory() as tmpdir:
        reg1 = ModelRegistry(registry_path=tmpdir)
        reg1.register(ModelInfo(name="p", version="1.0.0", format="gguf"))
        # Load a second registry from the same path
        reg2 = ModelRegistry(registry_path=tmpdir)
        assert reg2.get("p", "1.0.0") is not None
