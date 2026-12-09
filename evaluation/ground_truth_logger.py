
import csv
from pathlib import Path


class GroundTruthLogger:
    """
    Collects evaluation-only ground-truth records from CAGE4 Red agents.

    Supports HOST-level and SUBNET-level target classification.
    Red ground truth must never be supplied to the Detection Agent.
    """

    IGNORED_ACTIONS = {
        "Sleep",
        "RedSessionCheck",
    }

    SUBNET_ACTIONS = {
        "DiscoverRemoteSystems",
    }

    FIELD_NAMES = [
        "step",
        "red_agent",
        "action",
        "outcome",
        "target_scope",
        "source_hostname",
        "source_ip",
        "target_hostname",
        "target_ip",
        "target_subnet",
        "session_id",
        "duration",
        "route",
        "execution_logs",
    ]

    def __init__(self):
        self.records = []

    @staticmethod
    def _normalise(value):
        """Convert CAGE4 and NumPy values into CSV-friendly strings."""

        if value is None:
            return ""

        if hasattr(value, "tolist"):
            value = value.tolist()

        if isinstance(value, (list, tuple)):
            return " -> ".join(str(item) for item in value)

        return str(value)

    @staticmethod
    def _get_outcome(success):
        """Convert CAGE4 terminal success values into labels."""

        value = str(success).upper()

        if value == "TRUE":
            return "SUCCESS"

        if value == "FALSE":
            return "FAILURE"

        return None

    @staticmethod
    def _build_ip_hostname_map(controller):
        """Build an IP-to-hostname lookup from CAGE4."""

        hostname_ip_map = controller.state.hostname_ip_map

        return {
            str(ip): hostname
            for hostname, ip in hostname_ip_map.items()
        }

    @staticmethod
    def _resolve_target_hostname(attributes, ip_hostname_map):
        """Resolve a target IP to its CAGE4 hostname."""

        hostname = attributes.get("target_hostname")

        if hostname is None:
            hostname = attributes.get("hostname")

        if hostname:
            return str(hostname)

        target_ip = attributes.get("ip_address")

        if target_ip is None:
            target_ip = attributes.get("target_ip")

        if target_ip is None:
            return ""

        return ip_hostname_map.get(str(target_ip), "")

    @staticmethod
    def _classify_target_scope(action_name, attributes):
        """Classify whether the action targets a host or subnet."""

        if action_name in GroundTruthLogger.SUBNET_ACTIONS:
            return "SUBNET"

        if (
            attributes.get("hostname") is not None
            or attributes.get("target_hostname") is not None
            or attributes.get("ip_address") is not None
            or attributes.get("target_ip") is not None
        ):
            return "HOST"

        if attributes.get("subnet") is not None:
            return "SUBNET"

        return "UNKNOWN"

    @staticmethod
    def _resolve_source(controller, agent_name, action_object, attributes):
        """
        Resolve the actual originating IP using CAGE4 routing logic.

        The source hostname comes from the Red agent's session.
        The source IP is calculated using the action's inherited
        _get_originating_ip() method.
        """

        state = controller.state

        session_id = attributes.get("session")

        if session_id is None:
            return "", ""

        agent_sessions = state.sessions.get(agent_name, {})
        session = agent_sessions.get(session_id)

        if session is None:
            return "", ""

        source_hostname = session.hostname

        source_host = state.hosts.get(source_hostname)

        if source_host is None:
            return source_hostname, ""

        target_ip = attributes.get("ip_address")

        if target_ip is None:
            target_ip = attributes.get("target_ip")

        if target_ip is None:
            return source_hostname, ""

        originating_ip_method = getattr(
            action_object,
            "_get_originating_ip",
            None
        )

        if not callable(originating_ip_method):
            return source_hostname, ""

        try:
            source_ip = originating_ip_method(
                state,
                source_host,
                target_ip
            )

            return (
                source_hostname,
                GroundTruthLogger._normalise(source_ip)
            )

        except Exception:
            # Preserve the ground-truth record even if source
            # IP resolution is unavailable for this action.
            return source_hostname, ""

    def collect_step(self, controller, step):
        """Collect completed Red actions from the current simulation step."""

        new_records = []

        ip_hostname_map = self._build_ip_hostname_map(controller)

        for agent_name, observation_set in controller.observation.items():

            if not agent_name.startswith("red_agent"):
                continue

            for observation in observation_set.observations:

                data = observation.data
                action_object = data.get("action")

                if action_object is None:
                    continue

                action_name = type(action_object).__name__

                if action_name in self.IGNORED_ACTIONS:
                    continue

                outcome = self._get_outcome(data.get("success"))

                if outcome is None:
                    continue

                attributes = vars(action_object)

                target_ip = attributes.get("ip_address")

                if target_ip is None:
                    target_ip = attributes.get("target_ip")

                target_hostname = self._resolve_target_hostname(
                    attributes,
                    ip_hostname_map
                )

                source_hostname, source_ip = self._resolve_source(
                    controller,
                    agent_name,
                    action_object,
                    attributes
                )

                target_subnet = attributes.get("subnet")

                record = {
                    "step": step,
                    "red_agent": agent_name,
                    "action": action_name,
                    "outcome": outcome,
                    "target_scope": self._classify_target_scope(
                        action_name,
                        attributes
                    ),
                    "source_hostname": source_hostname,
                    "source_ip": source_ip,
                    "target_hostname": self._normalise(
                        target_hostname
                    ),
                    "target_ip": self._normalise(target_ip),
                    "target_subnet": self._normalise(target_subnet),
                    "session_id": self._normalise(
                        attributes.get("session")
                    ),
                    "duration": self._normalise(
                        attributes.get("duration")
                    ),
                    "route": self._normalise(
                        attributes.get("route")
                    ),
                    "execution_logs": self._normalise(
                        attributes.get("logs")
                    ),
                }

                self.records.append(record)
                new_records.append(record)

        return new_records

    def save_csv(self, filepath="evaluation/ground_truth.csv"):
        """Export ground-truth records into a CSV file."""

        output_path = Path(filepath)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with output_path.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as csv_file:

            writer = csv.DictWriter(
                csv_file,
                fieldnames=self.FIELD_NAMES
            )

            writer.writeheader()
            writer.writerows(self.records)

        return output_path

    def summary(self):
        """Return ground-truth collection statistics."""

        successful = sum(
            record["outcome"] == "SUCCESS"
            for record in self.records
        )

        failed = sum(
            record["outcome"] == "FAILURE"
            for record in self.records
        )

        resolved_targets = sum(
            bool(record["target_hostname"])
            for record in self.records
        )

        resolved_sources = sum(
            bool(record["source_hostname"])
            for record in self.records
        )

        resolved_source_ips = sum(
            bool(record["source_ip"])
            for record in self.records
        )

        scope_counts = {
            scope: sum(
                record["target_scope"] == scope
                for record in self.records
            )
            for scope in ("HOST", "SUBNET", "UNKNOWN")
        }

        return {
            "total_records": len(self.records),
            "successful_actions": successful,
            "failed_actions": failed,
            "resolved_target_hostnames": resolved_targets,
            "unresolved_target_hostnames": (
                len(self.records) - resolved_targets
            ),
            "resolved_source_hostnames": resolved_sources,
            "unresolved_source_hostnames": (
                len(self.records) - resolved_sources
            ),
            "resolved_source_ips": resolved_source_ips,
            "unresolved_source_ips": (
                len(self.records) - resolved_source_ips
            ),
            "target_scope_distribution": scope_counts,
        }
