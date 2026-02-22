"""Telemetry reporter -- periodic health reports to a central server (mock)."""

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from template_edge_inference.monitoring.health import HealthChecker

logger = logging.getLogger(__name__)


@dataclass
class TelemetryReport:
    """A single telemetry report payload."""

    node_id: str
    timestamp: float
    health_status: str
    checks: Dict[str, bool]
    details: Dict[str, str]
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "node_id": self.node_id,
            "timestamp": self.timestamp,
            "health_status": self.health_status,
            "checks": self.checks,
            "details": self.details,
            "metrics": self.metrics,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict())


class TelemetryReporter:
    """Generates and (mock) sends telemetry reports.

    In production, replace _send() with actual HTTP calls to a central
    telemetry collection service.
    """

    def __init__(
        self,
        node_id: str = "edge-node-001",
        health_checker: Optional[HealthChecker] = None,
        metrics_fn: Optional[Callable[[], Dict[str, Any]]] = None,
        alert_callback: Optional[Callable[[TelemetryReport], None]] = None,
    ):
        self._node_id = node_id
        self._health_checker = health_checker or HealthChecker()
        self._metrics_fn = metrics_fn
        self._alert_callback = alert_callback
        self._reports: List[TelemetryReport] = []
        self._last_status = "healthy"

    def generate_report(self) -> TelemetryReport:
        """Generate a telemetry report from current health and metrics."""
        health = self._health_checker.run_checks()
        metrics = self._metrics_fn() if self._metrics_fn else {}

        report = TelemetryReport(
            node_id=self._node_id,
            timestamp=time.time(),
            health_status=health.status,
            checks=health.checks,
            details=health.details,
            metrics=metrics,
        )
        return report

    def report(self) -> TelemetryReport:
        """Generate, store, and send a report. Alert on status degradation."""
        report = self.generate_report()
        self._reports.append(report)

        self._send(report)

        if report.health_status != "healthy" and self._last_status == "healthy":
            logger.warning(
                "Health degraded from %s to %s", self._last_status, report.health_status
            )
            if self._alert_callback:
                self._alert_callback(report)

        self._last_status = report.health_status
        return report

    def _send(self, report: TelemetryReport) -> bool:
        """Send report to central server (mock implementation)."""
        logger.info(
            "Telemetry report sent: node=%s status=%s",
            report.node_id,
            report.health_status,
        )
        return True

    @property
    def report_count(self) -> int:
        return len(self._reports)

    @property
    def last_report(self) -> Optional[TelemetryReport]:
        return self._reports[-1] if self._reports else None
