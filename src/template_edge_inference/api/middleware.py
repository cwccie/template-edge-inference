"""Request middleware -- rate limiting, validation, response formatting, error handling."""

import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


@dataclass
class RateLimitConfig:
    """Token bucket rate limiter configuration."""

    max_tokens: float = 100.0
    refill_rate: float = 10.0  # tokens per second


class TokenBucketRateLimiter:
    """Token bucket algorithm for request rate limiting."""

    def __init__(self, config: Optional[RateLimitConfig] = None):
        cfg = config or RateLimitConfig()
        self._max_tokens = cfg.max_tokens
        self._refill_rate = cfg.refill_rate
        self._tokens = self._max_tokens
        self._last_refill = time.monotonic()

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_refill
        self._tokens = min(self._max_tokens, self._tokens + elapsed * self._refill_rate)
        self._last_refill = now

    def allow(self, cost: float = 1.0) -> bool:
        """Check if a request is allowed. Consumes tokens if yes."""
        self._refill()
        if self._tokens >= cost:
            self._tokens -= cost
            return True
        return False

    @property
    def available_tokens(self) -> float:
        self._refill()
        return self._tokens


def validate_request(data: dict, required_fields: list) -> Optional[str]:
    """Validate that required fields are present. Returns error message or None."""
    missing = [f for f in required_fields if f not in data]
    if missing:
        return f"Missing required fields: {', '.join(missing)}"
    return None


def format_response(data: Any, status: str = "ok") -> Dict[str, Any]:
    """Wrap data in a standard response envelope."""
    return {
        "status": status,
        "data": data,
        "timestamp": time.time(),
    }


def format_error(message: str, status_code: int = 500, detail: str = "") -> Dict[str, Any]:
    """Format a standard error response."""
    return {
        "status": "error",
        "error": message,
        "detail": detail,
        "status_code": status_code,
        "timestamp": time.time(),
    }


class RequestMiddleware:
    """Middleware chain for request processing."""

    def __init__(self, rate_limiter: Optional[TokenBucketRateLimiter] = None):
        self._rate_limiter = rate_limiter or TokenBucketRateLimiter()

    def process_request(
        self, data: dict, required_fields: Optional[list] = None,
    ) -> Optional[Dict[str, Any]]:
        """Process an incoming request through the middleware chain.

        Returns an error dict if the request should be rejected, or None if OK.
        """
        if not self._rate_limiter.allow():
            return format_error("Rate limit exceeded", status_code=429)

        if required_fields:
            err = validate_request(data, required_fields)
            if err:
                return format_error(err, status_code=400)

        return None
