"""Tests for API middleware -- rate limiter, validation, formatting."""

from template_edge_inference.api.middleware import (
    RateLimitConfig,
    RequestMiddleware,
    TokenBucketRateLimiter,
    format_error,
    format_response,
    validate_request,
)


def test_rate_limiter_allows():
    limiter = TokenBucketRateLimiter(RateLimitConfig(max_tokens=5, refill_rate=0))
    assert limiter.allow() is True
    assert limiter.allow() is True


def test_rate_limiter_exhaustion():
    limiter = TokenBucketRateLimiter(RateLimitConfig(max_tokens=2, refill_rate=0))
    assert limiter.allow() is True
    assert limiter.allow() is True
    assert limiter.allow() is False


def test_validate_request_ok():
    err = validate_request({"inputs": [1, 2]}, ["inputs"])
    assert err is None


def test_validate_request_missing():
    err = validate_request({}, ["inputs", "model"])
    assert err is not None
    assert "inputs" in err


def test_format_response():
    resp = format_response({"value": 1})
    assert resp["status"] == "ok"
    assert resp["data"]["value"] == 1


def test_format_error():
    resp = format_error("bad request", status_code=400)
    assert resp["status"] == "error"
    assert resp["status_code"] == 400


def test_middleware_rate_limit():
    mw = RequestMiddleware(
        rate_limiter=TokenBucketRateLimiter(RateLimitConfig(max_tokens=1, refill_rate=0))
    )
    assert mw.process_request({"inputs": "x"}, ["inputs"]) is None
    err = mw.process_request({"inputs": "x"}, ["inputs"])
    assert err is not None
    assert err["status_code"] == 429
