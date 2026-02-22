"""Tests for inference cache -- LRU eviction and TTL expiration."""

import time

from template_edge_inference.inference.cache import InferenceCache


def test_put_and_get():
    cache = InferenceCache(max_size=10)
    cache.put("hello", {"result": 42})
    result = cache.get("hello")
    assert result == {"result": 42}


def test_cache_miss():
    cache = InferenceCache(max_size=10)
    assert cache.get("nonexistent") is None


def test_lru_eviction():
    cache = InferenceCache(max_size=2)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("c", 3)  # Should evict "a"
    assert cache.get("a") is None
    assert cache.get("b") == 2
    assert cache.get("c") == 3


def test_ttl_expiration():
    cache = InferenceCache(max_size=10, ttl_seconds=0.05)
    cache.put("expire-me", "value")
    assert cache.get("expire-me") == "value"
    time.sleep(0.1)
    assert cache.get("expire-me") is None


def test_evict_expired():
    cache = InferenceCache(max_size=10, ttl_seconds=0.05)
    cache.put("a", 1)
    cache.put("b", 2)
    time.sleep(0.1)
    removed = cache.evict_expired()
    assert removed == 2
    assert cache.size == 0


def test_invalidate():
    cache = InferenceCache(max_size=10)
    cache.put("x", 100)
    assert cache.invalidate("x") is True
    assert cache.get("x") is None
    assert cache.invalidate("x") is False


def test_clear():
    cache = InferenceCache(max_size=10)
    cache.put("a", 1)
    cache.put("b", 2)
    count = cache.clear()
    assert count == 2
    assert cache.size == 0


def test_hit_rate():
    cache = InferenceCache(max_size=10)
    cache.put("a", 1)
    cache.get("a")  # hit
    cache.get("b")  # miss
    assert cache.hit_rate == 0.5
