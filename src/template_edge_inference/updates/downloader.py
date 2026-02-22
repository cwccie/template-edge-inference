"""Model downloader -- download with progress, checksum verify, atomic replacement."""

import hashlib
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

logger = logging.getLogger(__name__)


@dataclass
class DownloadResult:
    """Result of a model download operation."""

    success: bool
    model_name: str
    version: str
    path: str = ""
    size_bytes: int = 0
    sha256: str = ""
    error: str = ""


class ModelDownloader:
    """Downloads models with progress tracking, checksum verification,
    and atomic file replacement.

    In production, replace _download_file() with actual HTTP download logic.
    """

    def __init__(
        self,
        download_dir: str = "./downloads",
        models_dir: str = "./models",
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ):
        self._download_dir = Path(download_dir)
        self._models_dir = Path(models_dir)
        self._download_dir.mkdir(parents=True, exist_ok=True)
        self._models_dir.mkdir(parents=True, exist_ok=True)
        self._progress_callback = progress_callback

    def download(
        self,
        url: str,
        model_name: str,
        version: str,
        expected_sha256: Optional[str] = None,
    ) -> DownloadResult:
        """Download a model, verify checksum, and atomically place it.

        Steps:
          1. Download to a temp file
          2. Verify checksum (if provided)
          3. Move to final location atomically
        """
        logger.info("Starting download: %s v%s from %s", model_name, version, url)

        try:
            # Step 1: Download to temp
            tmp_path = self._download_to_temp(url, model_name, version)

            # Step 2: Verify checksum
            actual_hash = self._compute_hash(tmp_path)
            if expected_sha256 and actual_hash != expected_sha256:
                os.unlink(tmp_path)
                return DownloadResult(
                    success=False,
                    model_name=model_name,
                    version=version,
                    error=f"Checksum mismatch: expected {expected_sha256}, got {actual_hash}",
                )

            # Step 3: Atomic move to final location
            final_path = self._models_dir / f"{model_name}-{version}"
            final_path.mkdir(parents=True, exist_ok=True)
            dest = final_path / os.path.basename(tmp_path)
            shutil.move(str(tmp_path), str(dest))

            size = dest.stat().st_size
            logger.info("Download complete: %s (%d bytes)", dest, size)

            return DownloadResult(
                success=True,
                model_name=model_name,
                version=version,
                path=str(dest),
                size_bytes=size,
                sha256=actual_hash,
            )

        except Exception as exc:
            logger.error("Download failed: %s", exc)
            return DownloadResult(
                success=False,
                model_name=model_name,
                version=version,
                error=str(exc),
            )

    def _download_to_temp(self, url: str, model_name: str, version: str) -> str:
        """Download URL content to a temporary file (mock).

        Replace with actual HTTP download in production.
        """
        fd, tmp_path = tempfile.mkstemp(
            dir=str(self._download_dir),
            prefix=f"{model_name}-{version}-",
            suffix=".tmp",
        )
        # Mock: write placeholder content
        with os.fdopen(fd, "wb") as f:
            content = f"mock-model-{model_name}-{version}".encode()
            f.write(content)
            if self._progress_callback:
                self._progress_callback(len(content), len(content))

        return tmp_path

    @staticmethod
    def _compute_hash(filepath: str) -> str:
        """Compute SHA-256 of a file."""
        h = hashlib.sha256()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()
