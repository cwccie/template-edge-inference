"""Input preprocessing -- tokenization, normalization, and feature extraction."""

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class PreprocessorConfig:
    """Configuration for the preprocessing pipeline."""

    normalize: bool = True
    tokenize: bool = False
    max_length: Optional[int] = None
    feature_extractors: List[str] = field(default_factory=list)


def tokenize_whitespace(text: str, max_length: Optional[int] = None) -> List[str]:
    """Simple whitespace tokenizer."""
    tokens = text.strip().split()
    if max_length is not None:
        tokens = tokens[:max_length]
    return tokens


def normalize_numerical(values: List[float]) -> List[float]:
    """Min-max normalize a list of numbers to [0, 1]."""
    if not values:
        return values
    arr = np.array(values, dtype=np.float64)
    vmin, vmax = arr.min(), arr.max()
    if vmax == vmin:
        return [0.5] * len(values)
    normalized = (arr - vmin) / (vmax - vmin)
    return normalized.tolist()


def extract_basic_features(text: str) -> Dict[str, float]:
    """Extract simple numerical features from text."""
    tokens = text.strip().split()
    return {
        "length": float(len(text)),
        "num_tokens": float(len(tokens)),
        "avg_token_length": float(np.mean([len(t) for t in tokens])) if tokens else 0.0,
    }


class PreprocessingPipeline:
    """Configurable preprocessing pipeline.

    Chains together tokenization, normalization, and feature extraction steps.
    """

    def __init__(self, config: Optional[PreprocessorConfig] = None):
        self._config = config or PreprocessorConfig()
        self._steps: List[Callable[[Any], Any]] = []
        self._build_pipeline()

    def _build_pipeline(self) -> None:
        if self._config.tokenize:
            self._steps.append(
                lambda x: tokenize_whitespace(x, self._config.max_length)
                if isinstance(x, str)
                else x
            )
        if self._config.normalize:
            self._steps.append(
                lambda x: normalize_numerical(x)
                if isinstance(x, list) and x and isinstance(x[0], (int, float))
                else x
            )

    def add_step(self, fn: Callable[[Any], Any]) -> None:
        """Add a custom processing step."""
        self._steps.append(fn)

    def process(self, inputs: Any) -> Any:
        """Run the full pipeline on inputs."""
        result = inputs
        for step in self._steps:
            result = step(result)
        return result
