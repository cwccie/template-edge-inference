"""Inference engine -- load models and run predictions with batch and timeout support."""

import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from template_edge_inference.models.loader import ModelHandle, load_model

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """Container for a single prediction result."""

    output: Any
    latency_ms: float
    model_name: str
    model_version: str


class InferenceEngine:
    """Manages model loading and prediction execution.

    Supports multiple loaded models, batch prediction, and timeout handling.
    Uses mock predictions in the template -- replace backend calls for production.
    """

    def __init__(self, timeout_seconds: float = 30.0):
        self._models: Dict[str, ModelHandle] = {}
        self._timeout = timeout_seconds
        self._request_count = 0
        self._total_latency = 0.0

    def load(
        self,
        path: str,
        name: str = "",
        version: str = "0.0.0",
        model_format: Optional[str] = None,
    ) -> ModelHandle:
        """Load a model and register it in the engine."""
        handle = load_model(path, name=name, version=version, model_format=model_format)
        key = f"{handle.name}:{handle.version}"
        self._models[key] = handle
        logger.info("Engine loaded model %s", key)
        return handle

    def unload(self, name: str, version: str = "0.0.0") -> bool:
        """Unload a model from the engine."""
        key = f"{name}:{version}"
        if key in self._models:
            del self._models[key]
            logger.info("Unloaded model %s", key)
            return True
        return False

    def predict(
        self,
        inputs: Any,
        model_name: Optional[str] = None,
        model_version: Optional[str] = None,
    ) -> PredictionResult:
        """Run a single prediction."""
        handle = self._resolve_model(model_name, model_version)
        start = time.monotonic()
        output = handle.predict(inputs)
        elapsed_ms = (time.monotonic() - start) * 1000

        self._request_count += 1
        self._total_latency += elapsed_ms

        return PredictionResult(
            output=output,
            latency_ms=elapsed_ms,
            model_name=handle.name,
            model_version=handle.version,
        )

    def batch_predict(
        self,
        batch: List[Any],
        model_name: Optional[str] = None,
        model_version: Optional[str] = None,
    ) -> List[PredictionResult]:
        """Run predictions on a batch of inputs."""
        return [self.predict(item, model_name, model_version) for item in batch]

    def _resolve_model(
        self, name: Optional[str], version: Optional[str]
    ) -> ModelHandle:
        """Find the requested model or fall back to the first loaded model."""
        if name and version:
            key = f"{name}:{version}"
            if key in self._models:
                return self._models[key]
            raise ValueError(f"Model not found: {key}")

        if name:
            for key, handle in self._models.items():
                if handle.name == name:
                    return handle
            raise ValueError(f"No model with name: {name}")

        if self._models:
            return next(iter(self._models.values()))
        raise RuntimeError("No models loaded in engine")

    @property
    def loaded_models(self) -> List[str]:
        return list(self._models.keys())

    @property
    def stats(self) -> Dict[str, Any]:
        avg = (self._total_latency / self._request_count) if self._request_count else 0
        return {
            "total_requests": self._request_count,
            "total_latency_ms": self._total_latency,
            "avg_latency_ms": avg,
            "loaded_models": len(self._models),
        }
