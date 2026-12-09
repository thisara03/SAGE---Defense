
import csv
import ipaddress
from collections import Counter
from pathlib import Path

from environment.cyborg_setup import create_cyborg_environment


class EventCorrelator:
    """
    Correlates Blue Detection Agent alerts with Red ground truth.

    Correlation levels:
      STRONG_SOURCE_TARGET_MATCH:
        Same simulation step, target hostname and source IP.

      PARTIAL_HOST_MATCH:
        Same simulation step and target hostname.

      PARTIAL_SOURCE_MATCH:
        Same simulation step and source IP.

      SAME_STEP_SUBNET_ASSOCIATION:
        Same simulation step and target subnet membership.

      UNMATCHED:
        No supported association found.

    Correlation does not independently establish causation.
    """

    def __init__(self, seed=42):

        self.seed = seed
        self.ground_truth = []
        self.alerts = []
        self.correlations = []

        env = create_cyborg_environment(
            steps=30,
            seed=seed
        )

        env.reset(seed=seed)

        self.hostname_ip_map = {
            hostname: str(ip)
            for hostname, ip in
            env.environment_controller.state.hostname_ip_map.items()
        }

    @staticmethod
    def load_csv(filepath):

        path = Path(filepath)

        if not path.exists():
            raise FileNotFoundError(
                f"Input file not found: {path}"
            )

        with path.open(
            "r",
            newline="",
            encoding="utf-8"
        ) as file:

            return list(csv.DictReader(file))

    def load_datasets(
        self,
        ground_truth_path,
        alerts_path
    ):

        self.ground_truth = self.load_csv(
            ground_truth_path
        )

        self.alerts = self.load_csv(
            alerts_path
        )

        print(
            "Ground-truth records:",
            len(self.ground_truth)
        )

        print(
            "Detection alerts:",
            len(self.alerts)
        )

    @staticmethod
    def _same_step(alert, record):

        return (
            str(alert.get("simulation_step", ""))
            == str(record.get("step", ""))
        )

    @staticmethod
    def _same_hostname(alert, record):

        alert_hostname = alert.get("hostname", "")
        target_hostname = record.get(
            "target_hostname",
            ""
        )

        return (
            bool(alert_hostname)
            and bool(target_hostname)
            and alert_hostname == target_hostname
        )

    @staticmethod
    def _same_source_ip(alert, record):

        alert_remote_ip = alert.get("remote_ip", "")
        red_source_ip = record.get("source_ip", "")

        if not alert_remote_ip or not red_source_ip:
            return False

        try:
            return (
                ipaddress.ip_address(alert_remote_ip)
                == ipaddress.ip_address(red_source_ip)
            )
        except ValueError:
            return False

    def _host_in_subnet(self, alert, record):

        hostname = alert.get("hostname", "")
        target_subnet = record.get(
            "target_subnet",
            ""
        )

        if not hostname or not target_subnet:
            return False

        host_ip = self.hostname_ip_map.get(hostname)

        if not host_ip:
            return False

        try:

            address = ipaddress.ip_address(host_ip)

            network = ipaddress.ip_network(
                target_subnet,
                strict=False
            )

            return address in network

        except ValueError:
            return False

    def correlate(self):

        self.correlations = []

        for alert in self.alerts:

            same_step_records = [
                record
                for record in self.ground_truth
                if self._same_step(alert, record)
            ]

            strong_matches = [
                record
                for record in same_step_records
                if (
                    record.get("target_scope") == "HOST"
                    and self._same_hostname(alert, record)
                    and self._same_source_ip(alert, record)
                )
            ]

            host_matches = [
                record
                for record in same_step_records
                if (
                    record.get("target_scope") == "HOST"
                    and self._same_hostname(alert, record)
                )
            ]

            source_matches = [
                record
                for record in same_step_records
                if self._same_source_ip(alert, record)
            ]

            subnet_matches = [
                record
                for record in same_step_records
                if (
                    record.get("target_scope") == "SUBNET"
                    and self._host_in_subnet(alert, record)
                )
            ]

            if strong_matches:

                status = "STRONG_SOURCE_TARGET_MATCH"
                matched_records = strong_matches
                basis = (
                    "SAME_STEP_HOSTNAME_AND_SOURCE_IP"
                )

            elif host_matches:

                status = "PARTIAL_HOST_MATCH"
                matched_records = host_matches
                basis = "SAME_STEP_AND_HOSTNAME"

            elif source_matches:

                status = "PARTIAL_SOURCE_MATCH"
                matched_records = source_matches
                basis = "SAME_STEP_AND_SOURCE_IP"

            elif subnet_matches:

                status = "SAME_STEP_SUBNET_ASSOCIATION"
                matched_records = subnet_matches
                basis = (
                    "SAME_STEP_AND_SUBNET_MEMBERSHIP"
                )

            else:

                status = "UNMATCHED"
                matched_records = []
                basis = "NO_SUPPORTED_ASSOCIATION"

            result = {
                "simulation_step": alert.get(
                    "simulation_step"
                ),
                "blue_agent": alert.get("blue_agent"),
                "alert_event_type": alert.get(
                    "event_type"
                ),
                "alert_severity": alert.get("severity"),
                "alert_hostname": alert.get("hostname"),
                "alert_remote_ip": alert.get("remote_ip"),
                "association_status": status,
                "association_basis": basis,
                "matched_red_actions": ";".join(
                    sorted({
                        record.get("action", "")
                        for record in matched_records
                    })
                ),
                "matched_red_agents": ";".join(
                    sorted({
                        record.get("red_agent", "")
                        for record in matched_records
                    })
                ),
                "matched_red_outcomes": ";".join(
                    sorted({
                        record.get("outcome", "")
                        for record in matched_records
                    })
                ),
                "matched_source_ips": ";".join(
                    sorted({
                        record.get("source_ip", "")
                        for record in matched_records
                        if record.get("source_ip")
                    })
                ),
                "matched_target_hostnames": ";".join(
                    sorted({
                        record.get("target_hostname", "")
                        for record in matched_records
                        if record.get("target_hostname")
                    })
                ),
                "matched_record_count": len(
                    matched_records
                ),
                "confirmed_attack_detection": (
                    "NOT_ESTABLISHED"
                ),
            }

            self.correlations.append(result)

        return self.correlations

    def summary(self):

        counts = Counter(
            item["association_status"]
            for item in self.correlations
        )

        return {
            "total_alerts": len(self.alerts),
            "strong_source_target_matches": counts[
                "STRONG_SOURCE_TARGET_MATCH"
            ],
            "partial_host_matches": counts[
                "PARTIAL_HOST_MATCH"
            ],
            "partial_source_matches": counts[
                "PARTIAL_SOURCE_MATCH"
            ],
            "same_step_subnet_associations": counts[
                "SAME_STEP_SUBNET_ASSOCIATION"
            ],
            "unmatched_alerts": counts["UNMATCHED"],
            "confirmed_attack_detections": 0,
            "attack_detection_status": "NOT_ESTABLISHED",
        }

    def save_report(
        self,
        filepath="evaluation/results/seed_42_correlation.csv"
    ):

        output_path = Path(filepath)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        fields = [
            "simulation_step",
            "blue_agent",
            "alert_event_type",
            "alert_severity",
            "alert_hostname",
            "alert_remote_ip",
            "association_status",
            "association_basis",
            "matched_red_actions",
            "matched_red_agents",
            "matched_red_outcomes",
            "matched_source_ips",
            "matched_target_hostnames",
            "matched_record_count",
            "confirmed_attack_detection",
        ]

        with output_path.open(
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fields
            )

            writer.writeheader()
            writer.writerows(self.correlations)

        return output_path


def main():

    seed = 42

    ground_truth_path = (
        f"evaluation/results/seed_{seed}_ground_truth.csv"
    )

    alerts_path = (
        f"evaluation/results/seed_{seed}_detection_alerts.csv"
    )

    correlator = EventCorrelator(seed=seed)

    correlator.load_datasets(
        ground_truth_path,
        alerts_path
    )

    correlator.correlate()

    print("\n========== CORRELATION SUMMARY ==========")

    for key, value in correlator.summary().items():

        print(f"{key}: {value}")

    output_path = correlator.save_report(
        f"evaluation/results/seed_{seed}_correlation.csv"
    )

    print("\nCorrelation report saved:")
    print(output_path.resolve())

    print("\n========== CORRELATION DETAILS ==========")

    for result in correlator.correlations:

        print(
            f"Step {result['simulation_step']} | "
            f"{result['alert_hostname']} | "
            f"{result['alert_remote_ip']} | "
            f"{result['association_status']} | "
            f"Red actions: "
            f"{result['matched_red_actions'] or 'None'} | "
            f"Red source IPs: "
            f"{result['matched_source_ips'] or 'None'}"
        )


if __name__ == "__main__":
    main()
