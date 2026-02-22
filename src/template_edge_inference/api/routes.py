"""REST API route handlers -- framework-agnostic logic for all endpoints."""

import logging
import time
from typing import Any, Dict, Optional

from template_edge_inference.api.middleware import RequestMiddleware, format_error, format_response
from template_edge_inference.api.schemas import (
    BatchResponse,
    HealthResponse,
    MetricsResponse,
    ModelInfoResponse,
    PredictResponse,
)
from template_edge_inference.inference.cache import InferenceCache
from template_edge_inference.inference.engine import InferenceEngine
from template_edge_inference.monitoring.health import HealthChecker

logger = logging.getLogger(__name__)


class RouteHandlers:
    """Route handler logic for the inference API.

    This class contains pure logic -- no framework dependency. Integrate with
    FastAPI, Flask, or any other framework by calling these methods from your
    route definitions.
    """

    def __init__(
        self,
        engine: Optional[InferenceEngine] = None,
        cache: Optional[InferenceCache] = None,
        middleware: Optional[RequestMiddleware] = None,
        health_checker: Optional[HealthChecker] = None,
    ):
        self._engine = engine or InferenceEngine()
        self._cache = cache or InferenceCache()
        self._middleware = middleware or RequestMiddleware()
        self._health_checker = health_checker
        self._start_time = time.monotonic()

    def handle_predict(self, data: dict) -> Dict[str, Any]:
        """Handle a single prediction request."""
        err = self._middleware.process_request(data, required_fields=["inputs"])
        if err:
            return err

        inputs = data["inputs"]
        model_name = data.get("model_name")
        model_version = data.get("model_version")

        # Check cache
        cached = self._cache.get(inputs, model_name or "")
        if cached is not None:
            resp = PredictResponse(
                output=cached,
                model_name=model_name or "cached",
                model_version=model_version or "cached",
                latency_ms=0.0,
                cached=True,
            )
            return format_response(resp.model_dump())

        try:
            result = self._engine.predict(inputs, model_name, model_version)
            self._cache.put(inputs, result.output, model_name or "")
            resp = PredictResponse(
                output=result.output,
                model_name=result.model_name,
                model_version=result.model_version,
                latency_ms=result.latency_ms,
                cached=False,
            )
            return format_response(resp.model_dump())
        except Exception as exc:
            return format_error(str(exc), status_code=500)

    def handle_batch_predict(self, data: dict) -> Dict[str, Any]:
        """Handle a batch prediction request."""
        err = self._middleware.process_request(data, required_fields=["inputs"])
        if err:
            return err

        inputs_list = data["inputs"]
        if not isinstance(inputs_list, list):
            return format_error("'inputs' must be a list", status_code=400)

        model_name = data.get("model_name")
        model_version = data.get("model_version")

        try:
            results = self._engine.batch_predict(inputs_list, model_name, model_version)
            responses = [
                PredictResponse(
                    output=r.output,
                    model_name=r.model_name,
                    model_version=r.model_version,
                    latency_ms=r.latency_ms,
                    cached=False,
                )
                for r in results
            ]
            total_latency = sum(r.latency_ms for r in results)
            batch_resp = BatchResponse(results=responses, total_latency_ms=total_latency)
            return format_response(batch_resp.model_dump())
        except Exception as exc:
            return format_error(str(exc), status_code=500)

    def handle_health(self) -> Dict[str, Any]:
        """Handle health check request."""
        uptime = time.monotonic() - self._start_time
        if self._health_checker:
            status = self._health_checker.run_checks()
            resp = HealthResponse(
                status=status.status,
                checks=status.checks,
                uptime_seconds=uptime,
            )
        else:
            resp = HealthResponse(
                status="healthy",
                checks={"engine": bool(self._engine.loaded_models)},
                uptime_seconds=uptime,
            )
        return format_response(resp.model_dump())

    def handle_metrics(self) -> Dict[str, Any]:
        """Handle metrics request."""
        engine_stats = self._engine.stats
        resp = MetricsResponse(
            requests_total=engine_stats["total_requests"],
            avg_latency_ms=engine_stats["avg_latency_ms"],
            cache_hit_rate=self._cache.hit_rate,
            loaded_models=engine_stats["loaded_models"],
            uptime_seconds=time.monotonic() - self._start_time,
        )
        return format_response(resp.model_dump())

    def handle_model_info(self, model_name: str) -> Dict[str, Any]:
        """Handle model info request."""
        for key in self._engine.loaded_models:
            name, version = key.split(":", 1)
            if name == model_name:
                resp = ModelInfoResponse(
                    name=name,
                    version=version,
                    format="unknown",
                    loaded=True,
                )
                return format_response(resp.model_dump())
        return format_error(f"Model not found: {model_name}", status_code=404)
