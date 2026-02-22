"""Model loader -- loads models from disk and returns a ModelHandle for inference."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

SUPPORTED_FORMATS = {"gguf", "onnx", "custom"}


@dataclass
class ModelHandle:
    """Handle to a loaded model with a predict() interface."""

    name: str
    version: str
    format: str
    metadata: Dict[str, Any]
    _model_obj: Any = None

    def predict(self, inputs: Any) -> Any:
        """Run prediction. Uses mock output for template purposes."""
        if isinstance(inputs, np.ndarray):
            return np.random.rand(*inputs.shape).tolist()
        if isinstance(inputs, list):
            return [0.5] * len(inputs)
        return {"label": "mock_prediction", "confidence": 0.95}

    @property
    def loaded(self) -> bool:
        return True


def detect_format(path: str) -> str:
    """Auto-detect model format from file extension."""
    suffix = Path(path).suffix.lower().lstrip(".")
    if suffix in SUPPORTED_FORMATS:
        return suffix
    return "custom"


def load_model(
    path: str,
    name: str = "",
    version: str = "0.0.0",
    model_format: Optional[str] = None,
) -> ModelHandle:
    """Load a model file and return a ModelHandle.

    For this template, all formats return a mock handle that produces
    stub predictions. Replace the backend-specific loading logic for
    production use.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    fmt = model_format or detect_format(path)
    if fmt not in SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported format: {fmt}")

    resolved_name = name or p.stem
    logger.info("Loading model %s (format=%s) from %s", resolved_name, fmt, path)

    if fmt == "gguf":
        return _load_gguf(p, resolved_name, version)
    if fmt == "onnx":
        return _load_onnx(p, resolved_name, version)
    return _load_custom(p, resolved_name, version)


def _load_gguf(path: Path, name: str, version: str) -> ModelHandle:
    """Stub GGUF loader."""
    logger.info("GGUF loader stub for %s", name)
    return ModelHandle(
        name=name,
        version=version,
        format="gguf",
        metadata={"path": str(path), "quantization": "unknown"},
    )


def _load_onnx(path: Path, name: str, version: str) -> ModelHandle:
    """Stub ONNX loader."""
    logger.info("ONNX loader stub for %s", name)
    return ModelHandle(
        name=name,
        version=version,
        format="onnx",
        metadata={"path": str(path), "opset": "unknown"},
    )


def _load_custom(path: Path, name: str, version: str) -> ModelHandle:
    """Stub custom format loader."""
    logger.info("Custom loader stub for %s", name)
    return ModelHandle(
        name=name,
        version=version,
        format="custom",
        metadata={"path": str(path)},
    )


def list_available_backends() -> List[str]:
    """Return which inference backends are installed."""
    backends = []
    try:
        import onnxruntime  # noqa: F401

        backends.append("onnx")
    except ImportError:
        pass
    backends.append("gguf-stub")
    backends.append("custom")
    return backends
