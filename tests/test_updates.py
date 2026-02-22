"""Tests for update checker and rollback."""

import tempfile

from template_edge_inference.updates.checker import UpdateChecker
from template_edge_inference.updates.rollback import RollbackManager


def test_update_checker_no_update():
    checker = UpdateChecker()
    result = checker.check("my-model", "1.0.0")
    # Mock returns "0.0.0" which is older than "1.0.0"
    assert result.available is False
    assert result.current_version == "1.0.0"


def test_version_comparison():
    assert UpdateChecker._version_is_newer("1.0.0", "2.0.0") is True
    assert UpdateChecker._version_is_newer("2.0.0", "1.0.0") is False
    assert UpdateChecker._version_is_newer("1.0.0", "1.0.0") is False
    assert UpdateChecker._version_is_newer("1.0.0", "1.0.1") is True


def test_rollback_manager():
    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = RollbackManager(model_name="test", state_dir=tmpdir, max_versions=3)
        mgr.record_deployment("1.0.0", "/models/v1")
        mgr.record_deployment("2.0.0", "/models/v2")

        assert mgr.current_version.version == "2.0.0"
        assert mgr.version_count == 2

        target = mgr.rollback()
        assert target is not None
        assert target.version == "1.0.0"


def test_rollback_no_target():
    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = RollbackManager(model_name="single", state_dir=tmpdir)
        mgr.record_deployment("1.0.0", "/models/v1")
        assert mgr.rollback() is None


def test_rollback_mark_unhealthy():
    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = RollbackManager(model_name="test", state_dir=tmpdir)
        mgr.record_deployment("1.0.0", "/path/v1")
        mgr.record_deployment("2.0.0", "/path/v2")
        mgr.record_deployment("3.0.0", "/path/v3")

        mgr.mark_unhealthy("2.0.0")
        target = mgr.get_rollback_target()
        assert target is not None
        assert target.version == "1.0.0"


def test_rollback_persistence():
    with tempfile.TemporaryDirectory() as tmpdir:
        mgr1 = RollbackManager(model_name="persist", state_dir=tmpdir)
        mgr1.record_deployment("1.0.0", "/path/v1")
        mgr1.record_deployment("2.0.0", "/path/v2")

        mgr2 = RollbackManager(model_name="persist", state_dir=tmpdir)
        assert mgr2.version_count == 2
        assert mgr2.current_version.version == "2.0.0"
