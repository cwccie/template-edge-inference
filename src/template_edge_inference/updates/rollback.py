"""Rollback manager -- keeps N previous versions and supports automatic rollback."""

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)


@dataclass
class VersionRecord:
    """Record of a deployed model version."""

    version: str
    path: str
    deployed_at: float
    healthy: bool = True

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "path": self.path,
            "deployed_at": self.deployed_at,
            "healthy": self.healthy,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "VersionRecord":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class RollbackManager:
    """Manages model version history and supports rollback operations.

    Keeps up to max_versions previous versions. Can automatically roll back
    to the last known good version if health degrades after an update.
    """

    def __init__(
        self,
        model_name: str,
        state_dir: str = "./rollback-state",
        max_versions: int = 3,
    ):
        self._model_name = model_name
        self._state_dir = Path(state_dir)
        self._state_dir.mkdir(parents=True, exist_ok=True)
        self._max_versions = max_versions
        self._state_file = self._state_dir / f"{model_name}-versions.json"
        self._versions: List[VersionRecord] = []
        self._load_state()

    def _load_state(self) -> None:
        if self._state_file.exists():
            try:
                data = json.loads(self._state_file.read_text())
                self._versions = [VersionRecord.from_dict(v) for v in data.get("versions", [])]
            except (json.JSONDecodeError, KeyError):
                self._versions = []

    def _save_state(self) -> None:
        data = {"model_name": self._model_name, "versions": [v.to_dict() for v in self._versions]}
        self._state_file.write_text(json.dumps(data, indent=2))

    def record_deployment(self, version: str, path: str) -> None:
        """Record a new version deployment."""
        record = VersionRecord(
            version=version,
            path=path,
            deployed_at=time.time(),
            healthy=True,
        )
        self._versions.append(record)

        # Prune old versions beyond max
        while len(self._versions) > self._max_versions + 1:
            removed = self._versions.pop(0)
            logger.info("Pruned old version: %s", removed.version)

        self._save_state()
        logger.info("Recorded deployment of %s v%s", self._model_name, version)

    def mark_unhealthy(self, version: str) -> None:
        """Mark a version as unhealthy."""
        for v in self._versions:
            if v.version == version:
                v.healthy = False
                self._save_state()
                logger.warning("Marked %s v%s as unhealthy", self._model_name, version)
                return

    def get_rollback_target(self) -> Optional[VersionRecord]:
        """Find the most recent healthy version that is not the current one."""
        if len(self._versions) < 2:
            return None
        for v in reversed(self._versions[:-1]):
            if v.healthy:
                return v
        return None

    def rollback(self) -> Optional[VersionRecord]:
        """Roll back to the last known good version.

        Returns the VersionRecord of the version rolled back to, or None
        if no suitable version is available.
        """
        target = self.get_rollback_target()
        if target is None:
            logger.error("No rollback target available for %s", self._model_name)
            return None

        if self._versions:
            current = self._versions[-1]
            current.healthy = False

        logger.info(
            "Rolling back %s to v%s (from v%s)",
            self._model_name,
            target.version,
            self._versions[-1].version if self._versions else "unknown",
        )

        # Move target to the end (make it current)
        self._versions.remove(target)
        self._versions.append(target)
        self._save_state()
        return target

    @property
    def current_version(self) -> Optional[VersionRecord]:
        return self._versions[-1] if self._versions else None

    @property
    def version_history(self) -> List[VersionRecord]:
        return list(self._versions)

    @property
    def version_count(self) -> int:
        return len(self._versions)
