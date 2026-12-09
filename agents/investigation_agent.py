
from datetime import datetime, timezone
import ipaddress


class InvestigationAgent:
    """
    SAGE-Defence Investigation Agent.

    Investigates Detection Agent alerts by correlating
    alert details with available CAGE4 observations.

    This agent does not execute defensive actions.
    """

    def __init__(self):
        self.investigation_history = []

    @staticmethod
    def _get_observation_data(observation):
        if hasattr(observation, "data"):
            return observation.data
        return observation

    @staticmethod
    def _valid_ip(value):
        try:
            return str(ipaddress.ip_address(str(value)))
        except (ValueError, TypeError):
            return None

    def investigate(self, alert, observation):

        if not isinstance(alert, dict):
            raise TypeError("Alert must be a dictionary")

        required_fields = [
            "event_type",
            "severity",
            "details"
        ]

        for field in required_fields:
            if field not in alert:
                raise ValueError(
                    f"Missing alert field: {field}"
                )

        details = alert["details"]

        if not isinstance(details, dict):
            raise ValueError("Alert details must be a dictionary")

        data = self._get_observation_data(observation)

        if not isinstance(data, dict):
            raise TypeError("Observation must be a dictionary")

        target_hostname = details.get("hostname")
        target_pid = details.get("pid")
        target_ip = self._valid_ip(details.get("remote_ip"))
        target_port = details.get("remote_port")

        evidence = []
        matching_hosts = []

        host_data = data.get(target_hostname)

        if isinstance(host_data, dict):

            matching_hosts.append(target_hostname)

            evidence.append({
                "evidence_type": "HOST_FOUND",
                "description": (
                    "The alert hostname exists in the supplied "
                    "CAGE4 observation."
                ),
                "observed": True
            })

            processes = host_data.get("Processes", [])

            if not isinstance(processes, list):
                processes = []

            matching_process = False
            matching_connection = False

            for process in processes:

                if not isinstance(process, dict):
                    continue

                process_pid = process.get(
                    "PID",
                    process.get("pid")
                )

                if (
                    target_pid is not None
                    and process_pid == target_pid
                ):
                    matching_process = True

                connections = process.get("Connections", [])

                if not isinstance(connections, list):
                    continue

                for connection in connections:

                    if not isinstance(connection, dict):
                        continue

                    remote_ip = self._valid_ip(
                        connection.get("remote_address")
                    )

                    try:
                        remote_port = int(
                            connection.get("remote_port")
                        )
                    except (ValueError, TypeError):
                        remote_port = None

                    if (
                        remote_ip == target_ip
                        and remote_port == target_port
                    ):
                        matching_connection = True

            if matching_process:
                evidence.append({
                    "evidence_type": "PROCESS_MATCH",
                    "description": (
                        "The reported process PID exists "
                        "on the observed host."
                    ),
                    "observed": True
                })

            if matching_connection:
                evidence.append({
                    "evidence_type": "CONNECTION_MATCH",
                    "description": (
                        "The reported remote IP and port "
                        "match a connection in the observation."
                    ),
                    "observed": True
                })

        else:
            evidence.append({
                "evidence_type": "HOST_NOT_FOUND",
                "description": (
                    "The alert hostname was not present "
                    "in the supplied observation."
                ),
                "observed": False
            })

        # Explainable confidence based on evidence completeness.
        evidence_score = 0

        if target_hostname in matching_hosts:
            evidence_score += 30

        if any(
            item["evidence_type"] == "PROCESS_MATCH"
            for item in evidence
        ):
            evidence_score += 30

        if any(
            item["evidence_type"] == "CONNECTION_MATCH"
            for item in evidence
        ):
            evidence_score += 40

        if evidence_score >= 90:
            confidence = "HIGH"
        elif evidence_score >= 50:
            confidence = "MEDIUM"
        else:
            confidence = "LOW"

        report = {
            "investigation_id": (
                f"INV-{len(self.investigation_history) + 1:05d}"
            ),
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "source_alert": {
                "event_type": alert["event_type"],
                "severity": alert["severity"]
            },
            "target": {
                "hostname": target_hostname,
                "pid": target_pid,
                "remote_ip": target_ip,
                "remote_port": target_port
            },
            "evidence": evidence,
            "evidence_score": evidence_score,
            "confidence": confidence,
            "assessment": (
                "Observed evidence supports the reported "
                "connection. This does not independently "
                "confirm malicious activity."
                if evidence_score >= 90
                else
                "Available evidence is incomplete. "
                "Further investigation is required."
            ),
            "recommended_next_step": (
                "Forward findings to the Defence Agent "
                "for safety-governed decision-making."
            )
        }

        self.investigation_history.append(report)

        return report

    def reset(self):
        self.investigation_history.clear()
