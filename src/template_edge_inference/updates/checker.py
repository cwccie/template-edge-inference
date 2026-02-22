"""Update checker -- polls a central registry for new model versions."""

import logging
import time
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class UpdateCheckResult:
    """Result of an update check."""

    available: bool
    current_version: str
    latest_version: str
    model_name: str
    download_url: str = ""
    release_notes: str = ""
    checked_at: float = 0.0

    def __post_init__(self):
        if not self.checked_at:
            self.checked_at = time.time()

    @property
    def summary(self) -> str:
        if self.available:
            return (
                f"Update available for {self.model_name}: "
                f"{self.current_version} -> {self.latest_version}"
            )
        return f"{self.model_name} is up to date (v{self.current_version})"


class UpdateChecker:
    """Checks a central registry for model updates.

    In production, replace _fetch_latest_version() with actual HTTP calls
    to your model registry API.
    """

    def __init__(
        self,
        registry_url: str = "https://models.example.com/api/v1",
        check_interval_seconds: float = 3600.0,
    ):
        self._registry_url = registry_url
        self._check_interval = check_interval_seconds
        self._last_check: float = 0.0
        self._last_result: Optional[UpdateCheckResult] = None

    def check(self, model_name: str, current_version: str) -> UpdateCheckResult:
        """Check if a newer version is available for the given model."""
        latest = self._fetch_latest_version(model_name)

        result = UpdateCheckResult(
            available=self._version_is_newer(current_version, latest),
            current_version=current_version,
            latest_version=latest,
            model_name=model_name,
            download_url=f"{self._registry_url}/models/{model_name}/versions/{latest}/download",
        )

        self._last_check = time.monotonic()
        self._last_result = result

        logger.info("Update check for %s: %s", model_name, result.summary)
        return result

    def should_check(self) -> bool:
        """Whether enough time has elapsed since the last check."""
        if self._last_check == 0:
            return True
        return (time.monotonic() - self._last_check) >= self._check_interval

    def _fetch_latest_version(self, model_name: str) -> str:
        """Fetch the latest version from the registry (mock).

        Replace with actual HTTP request in production.
        """
        logger.info("Mock registry query for %s at %s", model_name, self._registry_url)
        return "0.0.0"

    @staticmethod
    def _version_is_newer(current: str, candidate: str) -> bool:
        """Compare two semver-like version strings."""
        try:
            cur_parts = [int(x) for x in current.split(".")]
            can_parts = [int(x) for x in candidate.split(".")]
            return can_parts > cur_parts
        except (ValueError, AttributeError):
            return False

    @property
    def last_result(self) -> Optional[UpdateCheckResult]:
        return self._last_result
