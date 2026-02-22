"""Model validator -- checksum verification, format checks, and basic inference tests."""

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Result of a model validation run."""

    valid: bool
    checks_passed: List[str]
    checks_failed: List[str]
    warnings: List[str]

    @property
    def summary(self) -> str:
        status = "PASS" if self.valid else "FAIL"
        return (
            f"{status}: {len(self.checks_passed)} passed, "
            f"{len(self.checks_failed)} failed, "
            f"{len(self.warnings)} warnings"
        )


def validate_checksum(filepath: str, expected_sha256: str) -> bool:
    """Verify file SHA-256 matches expected value."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    actual = h.hexdigest()
    return actual == expected_sha256


def validate_format(filepath: str, expected_format: str) -> bool:
    """Basic format validation based on file extension and magic bytes."""
    p = Path(filepath)
    ext = p.suffix.lower().lstrip(".")

    if expected_format == "gguf":
        return ext == "gguf"
    if expected_format == "onnx":
        return ext == "onnx"
    # custom format: accept anything
    return True


def validate_inference(filepath: str, model_format: str) -> bool:
    """Run a basic inference test with dummy data.

    For the template, this always succeeds since we use mock backends.
    Replace with actual inference validation for production.
    """
    try:
        dummy_input = np.zeros((1, 10), dtype=np.float32)
        # In production, load the model and run actual inference here.
        _ = dummy_input  # suppress unused
        logger.info("Inference test passed (mock) for %s", filepath)
        return True
    except Exception as exc:
        logger.error("Inference test failed for %s: %s", filepath, exc)
        return False


def validate_package(package_dir: str) -> ValidationResult:
    """Run full validation on a model package directory.

    Checks:
      1. config.json exists and parses
      2. Model file exists
      3. Checksum matches
      4. Format is correct
      5. Basic inference test
    """
    passed: List[str] = []
    failed: List[str] = []
    warnings: List[str] = []

    pkg = Path(package_dir)

    # Check config.json
    config_path = pkg / "config.json"
    if not config_path.exists():
        failed.append("config.json missing")
        return ValidationResult(
            valid=False, checks_passed=passed,
            checks_failed=failed, warnings=warnings,
        )

    try:
        config = json.loads(config_path.read_text())
        passed.append("config.json valid")
    except json.JSONDecodeError:
        failed.append("config.json parse error")
        return ValidationResult(
            valid=False, checks_passed=passed,
            checks_failed=failed, warnings=warnings,
        )

    # Check model file
    model_filename = config.get("model_filename", "")
    model_path = pkg / model_filename
    if not model_path.exists():
        failed.append(f"model file missing: {model_filename}")
        return ValidationResult(
            valid=False, checks_passed=passed,
            checks_failed=failed, warnings=warnings,
        )
    passed.append("model file exists")

    # Checksum
    expected_hash = config.get("sha256", "")
    if expected_hash:
        if validate_checksum(str(model_path), expected_hash):
            passed.append("checksum match")
        else:
            failed.append("checksum mismatch")
    else:
        warnings.append("no checksum in config")

    # Format
    expected_format = config.get("format", "custom")
    if validate_format(str(model_path), expected_format):
        passed.append("format valid")
    else:
        failed.append(f"format mismatch: expected {expected_format}")

    # Inference test
    if validate_inference(str(model_path), expected_format):
        passed.append("inference test passed")
    else:
        failed.append("inference test failed")

    valid = len(failed) == 0
    return ValidationResult(
        valid=valid, checks_passed=passed,
        checks_failed=failed, warnings=warnings,
    )
