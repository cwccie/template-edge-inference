"""Output postprocessing -- label mapping, thresholding, top-k, formatting."""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class PostprocessorConfig:
    """Configuration for output postprocessing."""

    labels: Dict[int, str] = field(default_factory=dict)
    confidence_threshold: float = 0.0
    top_k: Optional[int] = None


def map_labels(scores: List[float], labels: Dict[int, str]) -> List[Tuple[str, float]]:
    """Map score indices to label names."""
    result = []
    for idx, score in enumerate(scores):
        label = labels.get(idx, f"class_{idx}")
        result.append((label, score))
    return result


def apply_threshold(
    predictions: List[Tuple[str, float]], threshold: float
) -> List[Tuple[str, float]]:
    """Filter predictions below a confidence threshold."""
    return [(label, score) for label, score in predictions if score >= threshold]


def top_k_selection(
    predictions: List[Tuple[str, float]], k: int
) -> List[Tuple[str, float]]:
    """Select top-k predictions by score."""
    return sorted(predictions, key=lambda x: x[1], reverse=True)[:k]


def format_output(predictions: List[Tuple[str, float]]) -> List[Dict[str, Any]]:
    """Format predictions as a list of dicts."""
    return [{"label": label, "confidence": round(score, 6)} for label, score in predictions]


class PostprocessingPipeline:
    """Configurable postprocessing pipeline."""

    def __init__(self, config: Optional[PostprocessorConfig] = None):
        self._config = config or PostprocessorConfig()

    def process(self, raw_output: Any) -> List[Dict[str, Any]]:
        """Run full postprocessing on model output.

        Expects raw_output to be a list of floats (scores per class).
        """
        if isinstance(raw_output, dict):
            return [raw_output]

        if not isinstance(raw_output, list):
            raw_output = [raw_output]

        # Ensure floats
        scores = [float(x) for x in raw_output]

        predictions = map_labels(scores, self._config.labels)

        if self._config.confidence_threshold > 0:
            predictions = apply_threshold(predictions, self._config.confidence_threshold)

        if self._config.top_k is not None:
            predictions = top_k_selection(predictions, self._config.top_k)

        return format_output(predictions)
