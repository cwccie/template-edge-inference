"""Local model registry -- tracks installed models and their metadata."""

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class ModelInfo:
    """Metadata for a registered model."""

    name: str
    version: str
    format: str  # gguf, onnx, custom
    size_bytes: int = 0
    sha256: str = ""
    description: str = ""
    tags: Dict[str, str] = field(default_factory=dict)
    downloaded: bool = False
    path: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelInfo":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


class ModelRegistry:
    """Manages a local registry of model metadata stored as JSON."""

    def __init__(self, registry_path: Optional[str] = None):
        self._path = Path(registry_path or "./models")
        self._index_file = self._path / "registry.json"
        self._models: Dict[str, ModelInfo] = {}
        self._path.mkdir(parents=True, exist_ok=True)
        self._load()

    def _load(self) -> None:
        if self._index_file.exists():
            try:
                data = json.loads(self._index_file.read_text())
                for key, entry in data.get("models", {}).items():
                    self._models[key] = ModelInfo.from_dict(entry)
                logger.info("Loaded %d models from registry", len(self._models))
            except (json.JSONDecodeError, KeyError):
                logger.warning("Corrupt registry file, starting fresh")
                self._models = {}

    def _save(self) -> None:
        data = {"models": {k: v.to_dict() for k, v in self._models.items()}}
        self._index_file.write_text(json.dumps(data, indent=2))

    @staticmethod
    def _key(name: str, version: str) -> str:
        return f"{name}:{version}"

    def register(self, info: ModelInfo) -> None:
        """Register or update a model entry."""
        key = self._key(info.name, info.version)
        self._models[key] = info
        self._save()
        logger.info("Registered model %s", key)

    def unregister(self, name: str, version: str) -> bool:
        """Remove a model entry. Returns True if it existed."""
        key = self._key(name, version)
        if key in self._models:
            del self._models[key]
            self._save()
            return True
        return False

    def get(self, name: str, version: str) -> Optional[ModelInfo]:
        """Retrieve model info by name and version."""
        return self._models.get(self._key(name, version))

    def list_models(self) -> List[ModelInfo]:
        """Return all registered models."""
        return list(self._models.values())

    def list_names(self) -> List[str]:
        """Return unique model names."""
        return list({m.name for m in self._models.values()})

    def latest_version(self, name: str) -> Optional[ModelInfo]:
        """Return the model entry with the highest version string for a given name."""
        candidates = [m for m in self._models.values() if m.name == name]
        if not candidates:
            return None
        return max(candidates, key=lambda m: m.version)

    @staticmethod
    def compute_hash(filepath: str) -> str:
        """Compute SHA-256 hash of a file."""
        h = hashlib.sha256()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()

    @property
    def registry_path(self) -> Path:
        return self._path

    def __len__(self) -> int:
        return len(self._models)
