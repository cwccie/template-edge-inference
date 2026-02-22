"""Request and response schemas using Pydantic."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """Request body for single prediction."""

    inputs: Any = Field(..., description="Model input data")
    model_name: Optional[str] = Field(None, description="Target model name")
    model_version: Optional[str] = Field(None, description="Target model version")
    parameters: Dict[str, Any] = Field(default_factory=dict, description="Extra parameters")


class PredictResponse(BaseModel):
    """Response body for single prediction."""

    output: Any = Field(..., description="Prediction output")
    model_name: str = Field(..., description="Model that produced the prediction")
    model_version: str = Field(..., description="Model version used")
    latency_ms: float = Field(..., description="Inference latency in milliseconds")
    cached: bool = Field(False, description="Whether result came from cache")


class BatchRequest(BaseModel):
    """Request body for batch prediction."""

    inputs: List[Any] = Field(..., description="List of input items")
    model_name: Optional[str] = None
    model_version: Optional[str] = None


class BatchResponse(BaseModel):
    """Response body for batch prediction."""

    results: List[PredictResponse]
    total_latency_ms: float


class ModelInfoResponse(BaseModel):
    """Model information response."""

    name: str
    version: str
    format: str
    size_bytes: int = 0
    sha256: str = ""
    loaded: bool = False


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(..., description="healthy, degraded, or unhealthy")
    checks: Dict[str, bool] = Field(default_factory=dict)
    uptime_seconds: float = 0.0
    version: str = ""


class MetricsResponse(BaseModel):
    """Metrics endpoint response."""

    requests_total: int = 0
    avg_latency_ms: float = 0.0
    cache_hit_rate: float = 0.0
    loaded_models: int = 0
    uptime_seconds: float = 0.0


class ErrorResponse(BaseModel):
    """Standard error response."""

    error: str
    detail: str = ""
    status_code: int = 500
