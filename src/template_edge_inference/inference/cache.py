"""Inference cache -- LRU cache with TTL-based expiration."""

import hashlib
import json
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class CacheEntry:
    """Single cached inference result."""

    key: str
    value: Any
    created_at: float
    hits: int = 0


class InferenceCache:
    """LRU cache for inference results with TTL expiration.

    Args:
        max_size: Maximum number of entries.
        ttl_seconds: Time-to-live for each entry. 0 means no expiration.
    """

    def __init__(self, max_size: int = 1000, ttl_seconds: float = 3600.0):
        self._max_size = max_size
        self._ttl = ttl_seconds
        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._total_hits = 0
        self._total_misses = 0

    @staticmethod
    def _make_key(inputs: Any, model_name: str = "") -> str:
        """Generate a deterministic cache key from inputs."""
        raw = json.dumps({"input": inputs, "model": model_name}, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode()).hexdigest()[:32]

    def get(self, inputs: Any, model_name: str = "") -> Optional[Any]:
        """Look up a cached result. Returns None on miss or expired entry."""
        key = self._make_key(inputs, model_name)
        entry = self._cache.get(key)

        if entry is None:
            self._total_misses += 1
            return None

        if self._ttl > 0 and (time.monotonic() - entry.created_at) > self._ttl:
            del self._cache[key]
            self._total_misses += 1
            logger.debug("Cache entry expired: %s", key)
            return None

        # Move to end (most recently used)
        self._cache.move_to_end(key)
        entry.hits += 1
        self._total_hits += 1
        return entry.value

    def put(self, inputs: Any, result: Any, model_name: str = "") -> None:
        """Store a result in the cache."""
        key = self._make_key(inputs, model_name)

        if key in self._cache:
            self._cache.move_to_end(key)
            self._cache[key].value = result
            self._cache[key].created_at = time.monotonic()
            return

        if len(self._cache) >= self._max_size:
            evicted_key, _ = self._cache.popitem(last=False)
            logger.debug("Evicted cache entry: %s", evicted_key)

        self._cache[key] = CacheEntry(
            key=key, value=result, created_at=time.monotonic()
        )

    def invalidate(self, inputs: Any, model_name: str = "") -> bool:
        """Remove a specific entry. Returns True if it existed."""
        key = self._make_key(inputs, model_name)
        if key in self._cache:
            del self._cache[key]
            return True
        return False

    def clear(self) -> int:
        """Clear all entries. Returns count of removed entries."""
        count = len(self._cache)
        self._cache.clear()
        return count

    def evict_expired(self) -> int:
        """Remove all expired entries. Returns count removed."""
        if self._ttl <= 0:
            return 0
        now = time.monotonic()
        expired = [
            k for k, v in self._cache.items() if (now - v.created_at) > self._ttl
        ]
        for k in expired:
            del self._cache[k]
        return len(expired)

    @property
    def size(self) -> int:
        return len(self._cache)

    @property
    def hit_rate(self) -> float:
        total = self._total_hits + self._total_misses
        return self._total_hits / total if total > 0 else 0.0

    @property
    def stats(self) -> dict:
        return {
            "size": self.size,
            "max_size": self._max_size,
            "ttl_seconds": self._ttl,
            "total_hits": self._total_hits,
            "total_misses": self._total_misses,
            "hit_rate": round(self.hit_rate, 4),
        }
