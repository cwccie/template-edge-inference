"""Tests for postprocessor."""

from template_edge_inference.inference.postprocessor import (
    PostprocessingPipeline,
    PostprocessorConfig,
    apply_threshold,
    map_labels,
    top_k_selection,
)


def test_map_labels():
    result = map_labels([0.9, 0.1], {0: "cat", 1: "dog"})
    assert result[0] == ("cat", 0.9)
    assert result[1] == ("dog", 0.1)


def test_apply_threshold():
    preds = [("cat", 0.9), ("dog", 0.1), ("bird", 0.5)]
    result = apply_threshold(preds, 0.3)
    assert len(result) == 2


def test_top_k():
    preds = [("a", 0.3), ("b", 0.9), ("c", 0.6)]
    result = top_k_selection(preds, 2)
    assert result[0][0] == "b"
    assert len(result) == 2


def test_pipeline():
    config = PostprocessorConfig(
        labels={0: "cat", 1: "dog", 2: "bird"},
        confidence_threshold=0.2,
        top_k=2,
    )
    pipeline = PostprocessingPipeline(config=config)
    result = pipeline.process([0.9, 0.1, 0.5])
    assert len(result) == 2
    assert result[0]["label"] == "cat"
