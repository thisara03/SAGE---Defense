
import csv
import json
from collections import defaultdict
from pathlib import Path


class AlertCorrelator:
    """
    Groups related detection alerts into security incidents.

    Correlation fields:
        - Simulation step
        - Blue agent
        - Target hostname
        - Remote IP

    Port differences do not prevent correlation.
    Original alert evidence, including ports, is preserved.

    Correlation does not independently confirm an attack.
    """

    SEVERITY_RANK = {
        "LOW": 1,
        "MEDIUM": 2,
        "HIGH": 3,
        "CRITICAL": 4,
    }

    def __init__(self):
        self.incidents = []

    @staticmethod
    def _correlation_key(alert):
        details = alert["details"]

        return (
            alert.get("simulation_step"),
            alert.get("blue_agent"),
            details.get("hostname"),
            details.get("remote_ip"),
        )

    @staticmethod
    def _validate_alert(alert):
        if not isinstance(alert, dict):
            raise TypeError("Each alert must be a dictionary")

        if not isinstance(alert.get("details"), dict):
            raise ValueError(
                "Alert must contain a details dictionary"
            )

        required_fields = (
            "simulation_step",
            "blue_agent",
            "event_type",
            "severity",
        )

        missing = [
            field for field in required_fields
            if field not in alert
        ]

        if missing:
            raise ValueError(
                f"Alert is missing required fields: {missing}"
            )

    @classmethod
    def _highest_severity(cls, alerts):
        valid = [
            alert["severity"]
            for alert in alerts
            if alert.get("severity") in cls.SEVERITY_RANK
        ]

        if not valid:
            return "UNKNOWN"

        return max(
            valid,
            key=lambda severity: cls.SEVERITY_RANK[severity]
        )

    def correlate(self, alerts):

        if not isinstance(alerts, (list, tuple)):
            raise TypeError("alerts must be a list or tuple")

        grouped = defaultdict(list)

        for alert in alerts:
            self._validate_alert(alert)

            key = self._correlation_key(alert)
            grouped[key].append(alert)

        incidents = []

        sorted_groups = sorted(
            grouped.items(),
            key=lambda item: tuple(
                str(value) for value in item[0]
            )
        )

        for index, (key, related_alerts) in enumerate(
            sorted_groups,
            start=1
        ):

            (
                simulation_step,
                blue_agent,
                hostname,
                remote_ip,
            ) = key

            event_types = sorted({
                alert["event_type"]
                for alert in related_alerts
            })

            severities = sorted({
                alert["severity"]
                for alert in related_alerts
            })

            # Preserve every distinct observed port.
            remote_ports = sorted({
                alert["details"].get("remote_port")
                for alert in related_alerts
                if alert["details"].get("remote_port") is not None
            }, key=str)

            local_ports = sorted({
                alert["details"].get("local_port")
                for alert in related_alerts
                if alert["details"].get("local_port") is not None
            }, key=str)

            incident = {
                "incident_id": f"INC-{index:06d}",
                "simulation_step": simulation_step,
                "blue_agent": blue_agent,
                "hostname": hostname,
                "remote_ip": remote_ip,
                "remote_ports": remote_ports,
                "local_ports": local_ports,
                "incident_severity": self._highest_severity(
                    related_alerts
                ),
                "alert_count": len(related_alerts),
                "indicator_count": len(event_types),
                "event_types": event_types,
                "original_severities": severities,
                "correlation_reason": (
                    "Same simulation step, Blue agent, "
                    "target hostname and remote IP. "
                    "Port differences are retained as evidence."
                ),
                "original_alerts": [
                    dict(alert) for alert in related_alerts
                ],
                "attack_confirmed": False,
            }

            incidents.append(incident)

        self.incidents = incidents
        return incidents

    def save_csv(self, filepath):

        if not self.incidents:
            raise ValueError(
                "No incidents available. Run correlate() first."
            )

        fields = [
            "incident_id",
            "simulation_step",
            "blue_agent",
            "hostname",
            "remote_ip",
            "remote_ports",
            "local_ports",
            "incident_severity",
            "alert_count",
            "indicator_count",
            "event_types",
            "original_severities",
            "correlation_reason",
            "original_alerts",
            "attack_confirmed",
        ]

        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fields
            )

            writer.writeheader()

            for incident in self.incidents:

                row = dict(incident)

                row["remote_ports"] = json.dumps(
                    row["remote_ports"]
                )

                row["local_ports"] = json.dumps(
                    row["local_ports"]
                )

                row["event_types"] = json.dumps(
                    row["event_types"]
                )

                row["original_severities"] = json.dumps(
                    row["original_severities"]
                )

                row["original_alerts"] = json.dumps(
                    row["original_alerts"],
                    default=str
                )

                writer.writerow(row)

        return path

    def summary(self):

        severity_counts = defaultdict(int)

        for incident in self.incidents:
            severity_counts[
                incident["incident_severity"]
            ] += 1

        return {
            "total_incidents": len(self.incidents),

            "total_original_alerts": sum(
                incident["alert_count"]
                for incident in self.incidents
            ),

            "multi_alert_incidents": sum(
                incident["alert_count"] > 1
                for incident in self.incidents
            ),

            "severity_distribution": dict(
                severity_counts
            ),
        }
