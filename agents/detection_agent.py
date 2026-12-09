
from collections import defaultdict
from datetime import datetime, timezone, timedelta
import ipaddress


class DetectionAgent:
    """
    Rule-based security event detector for SAGE-Defence.

    Analyses raw CAGE4 observations and generates
    structured alerts. Does not execute defence actions.
    """

    def __init__(
        self,
        time_window_seconds=60,
        repeated_connection_threshold=5
    ):
        self.time_window = timedelta(
            seconds=time_window_seconds
        )

        self.repeated_connection_threshold = (
            repeated_connection_threshold
        )

        self.suspicious_ports = {1337, 4444, 5555}

        self.connection_history = defaultdict(list)
        self.alert_history = []
        self.active_alert_keys = set()

    @staticmethod
    def parse_ip(value):
        try:
            return ipaddress.ip_address(str(value))
        except (ValueError, TypeError):
            return None

    @staticmethod
    def parse_port(value):
        try:
            port = int(value)
            return port if 0 <= port <= 65535 else None
        except (ValueError, TypeError):
            return None

    def _record_connection(self, event_key, current_time):
        history = self.connection_history[event_key]

        cutoff = current_time - self.time_window

        history[:] = [
            timestamp
            for timestamp in history
            if timestamp >= cutoff
        ]

        history.append(current_time)

        return len(history)

    def _create_alert(
        self,
        event_type,
        severity,
        description,
        details,
        alerts
    ):
        alert_key = (
            event_type,
            details["hostname"],
            details["remote_ip"],
            details["remote_port"]
        )

        if alert_key in self.active_alert_keys:
            return

        alert = {
            "event_type": event_type,
            "severity": severity,
            "description": description,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "details": details.copy()
        }

        alerts.append(alert)
        self.alert_history.append(alert)
        self.active_alert_keys.add(alert_key)

    def analyse_observation(
        self,
        observation,
        agent_name=None,
        current_time=None
    ):

        data = (
            observation.data
            if hasattr(observation, "data")
            else observation
        )

        if not isinstance(data, dict):
            raise TypeError("Observation must be a dictionary")

        if current_time is None:
            current_time = datetime.now(timezone.utc)

        if current_time.tzinfo is None:
            raise ValueError(
                "current_time must be timezone-aware"
            )

        alerts = []

        for hostname, host_data in data.items():

            if not isinstance(host_data, dict):
                continue

            if "System info" not in host_data:
                continue

            processes = host_data.get("Processes", [])

            if not isinstance(processes, list):
                continue

            for process in processes:

                if not isinstance(process, dict):
                    continue

                pid = process.get("PID", process.get("pid"))

                connections = process.get("Connections", [])

                if not isinstance(connections, list):
                    continue

                for connection in connections:

                    if not isinstance(connection, dict):
                        continue

                    remote_ip = self.parse_ip(
                        connection.get("remote_address")
                    )

                    remote_port = self.parse_port(
                        connection.get("remote_port")
                    )

                    local_port = self.parse_port(
                        connection.get("local_port")
                    )

                    remote_ip_text = (
                        str(remote_ip)
                        if remote_ip is not None
                        else None
                    )

                    event_key = (
                        hostname,
                        remote_ip_text,
                        remote_port
                    )

                    connection_count = self._record_connection(
                        event_key,
                        current_time
                    )

                    details = {
                        "agent": agent_name,
                        "hostname": hostname,
                        "pid": pid,
                        "remote_ip": remote_ip_text,
                        "remote_port": remote_port,
                        "local_port": local_port,
                        "observations_in_window": connection_count
                    }

                    suspicious_port = (
                        remote_port in self.suspicious_ports
                    )

                    repeated_connection = (
                        connection_count
                        >= self.repeated_connection_threshold
                    )

                    # Multiple indicators increase severity.
                    if suspicious_port and repeated_connection:

                        self._create_alert(
                            "SUSPICIOUS_REPEATED_CONNECTION",
                            "HIGH",
                            (
                                "A configured suspicious port and "
                                "repeated endpoint observations "
                                "were detected."
                            ),
                            details,
                            alerts
                        )

                    elif suspicious_port:

                        self._create_alert(
                            "SUSPICIOUS_REMOTE_PORT",
                            "MEDIUM",
                            (
                                "Connection observed on a configured "
                                "suspicious remote port."
                            ),
                            details,
                            alerts
                        )

                    elif repeated_connection:

                        self._create_alert(
                            "REPEATED_CONNECTION",
                            "LOW",
                            (
                                "Repeated observations of the same "
                                "remote endpoint were detected."
                            ),
                            details,
                            alerts
                        )

        return alerts

    def reset(self):
        self.connection_history.clear()
        self.alert_history.clear()
        self.active_alert_keys.clear()
