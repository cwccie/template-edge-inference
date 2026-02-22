"""Tests for preprocessor."""

from template_edge_inference.inference.preprocessor import (
    PreprocessingPipeline,
    PreprocessorConfig,
    extract_basic_features,
    normalize_numerical,
    tokenize_whitespace,
)


def test_tokenize_whitespace():
    tokens = tokenize_whitespace("hello world foo")
    assert tokens == ["hello", "world", "foo"]


def test_tokenize_max_length():
    tokens = tokenize_whitespace("a b c d e", max_length=3)
    assert len(tokens) == 3


def test_normalize_numerical():
    result = normalize_numerical([0.0, 5.0, 10.0])
    assert abs(result[0] - 0.0) < 1e-6
    assert abs(result[1] - 0.5) < 1e-6
    assert abs(result[2] - 1.0) < 1e-6


def test_normalize_constant():
    result = normalize_numerical([5.0, 5.0, 5.0])
    assert all(v == 0.5 for v in result)


def test_extract_features():
    features = extract_basic_features("hello world")
    assert features["num_tokens"] == 2.0
    assert features["length"] == 11.0


def test_pipeline():
    config = PreprocessorConfig(tokenize=True, normalize=False, max_length=5)
    pipeline = PreprocessingPipeline(config=config)
    result = pipeline.process("one two three four five six")
    assert isinstance(result, list)
    assert len(result) == 5
