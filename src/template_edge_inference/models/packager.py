"""Model packager -- creates versioned deployment packages from model files."""

import hashlib
import json
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger(__name__)


@dataclass
class PackageManifest:
    """Manifest describing a packaged model."""

    name: str
    version: str
    format: str
    model_filename: str
    sha256: str
    size_bytes: int
    metadata: Dict[str, str]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "version": self.version,
            "format": self.format,
            "model_filename": self.model_filename,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "metadata": self.metadata,
        }


def compute_sha256(filepath: Path) -> str:
    """Compute SHA-256 of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def package_model(
    model_path: str,
    name: str,
    version: str,
    model_format: str,
    output_dir: str,
    metadata: Optional[Dict[str, str]] = None,
) -> PackageManifest:
    """Package a model file into a versioned directory with manifest and checksums.

    Creates:
        <output_dir>/<name>-<version>/
            model.<ext>
            config.json
            checksums.sha256
    """
    src = Path(model_path)
    if not src.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    pkg_dir = Path(output_dir) / f"{name}-{version}"
    pkg_dir.mkdir(parents=True, exist_ok=True)

    ext = src.suffix or f".{model_format}"
    dest_filename = f"model{ext}"
    dest = pkg_dir / dest_filename
    shutil.copy2(str(src), str(dest))

    file_hash = compute_sha256(dest)
    size = dest.stat().st_size

    manifest = PackageManifest(
        name=name,
        version=version,
        format=model_format,
        model_filename=dest_filename,
        sha256=file_hash,
        size_bytes=size,
        metadata=metadata or {},
    )

    config_path = pkg_dir / "config.json"
    config_path.write_text(json.dumps(manifest.to_dict(), indent=2))

    checksums_path = pkg_dir / "checksums.sha256"
    checksums_path.write_text(f"{file_hash}  {dest_filename}\n")

    logger.info("Packaged model %s v%s to %s (%d bytes)", name, version, pkg_dir, size)
    return manifest


def load_manifest(package_dir: str) -> PackageManifest:
    """Load a PackageManifest from a package directory's config.json."""
    config_path = Path(package_dir) / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"No config.json in {package_dir}")
    data = json.loads(config_path.read_text())
    return PackageManifest(**data)
