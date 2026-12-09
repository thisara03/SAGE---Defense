
import tempfile
import unittest
from pathlib import Path

from evaluation.alert_correlator import AlertCorrelator


def make_alert(
    event_type,
    severity,
    simulation_step=10,
    blue_agent="blue_agent_0",
    hostname="restricted_zone_a_subnet_user_host_1",
    remote_ip="10.0.22.95",
    remote_port=4444,
    local_port=22,
):
    return {
        "simulation_step": simulation_step,
        "blue_agent": blue_agent,
        "event_type": event_type,
        "severity": severity,
        "description": f"Test alert: {event_type}",
        "details": {
            "hostname": hostname,
            "remote_ip": remote_ip,
            "remote_port": remote_port,
            "local_port": local_port,
            "pid": 8125,
        },
    }


class TestAlertCorrelator(unittest.TestCase):

    def setUp(self):
        self.correlator = AlertCorrelator()

    def test_related_alerts_grouped(self):
        alerts = [
            make_alert("REPEATED_CONNECTION", "LOW"),
            make_alert("SUSPICIOUS_REMOTE_PORT", "MEDIUM"),
        ]

        incidents = self.correlator.correlate(alerts)

        self.assertEqual(len(incidents), 1)
        self.assertEqual(incidents[0]["alert_count"], 2)
        self.assertEqual(incidents[0]["indicator_count"], 2)

    def test_highest_severity_preserved(self):
        alerts = [
            make_alert("REPEATED_CONNECTION", "LOW"),
            make_alert("SUSPICIOUS_REMOTE_PORT", "MEDIUM"),
        ]

        incidents = self.correlator.correlate(alerts)

        self.assertEqual(
            incidents[0]["incident_severity"],
            "MEDIUM"
        )

    def test_different_simulation_steps_not_grouped(self):
        alerts = [
            make_alert(
                "REPEATED_CONNECTION",
                "LOW",
                simulation_step=10
            ),
            make_alert(
                "REPEATED_CONNECTION",
                "LOW",
                simulation_step=11
            ),
        ]

        incidents = self.correlator.correlate(alerts)

        self.assertEqual(len(incidents), 2)

    def test_different_blue_agents_not_grouped(self):
        alerts = [
            make_alert(
                "REPEATED_CONNECTION",
                "LOW",
                blue_agent="blue_agent_0"
            ),
            make_alert(
                "REPEATED_CONNECTION",
                "LOW",
                blue_agent="blue_agent_1"
            ),
        ]

        incidents = self.correlator.correlate(alerts)

        self.assertEqual(len(incidents), 2)

    def test_different_hosts_not_grouped(self):
        alerts = [
            make_alert(
                "REPEATED_CONNECTION",
                "LOW",
                hostname="host_a"
            ),
            make_alert(
                "REPEATED_CONNECTION",
                "LOW",
                hostname="host_b"
            ),
        ]

        incidents = self.correlator.correlate(alerts)

        self.assertEqual(len(incidents), 2)

    def test_different_remote_ips_not_grouped(self):
        alerts = [
            make_alert(
                "SUSPICIOUS_REMOTE_PORT",
                "MEDIUM",
                remote_ip="10.0.22.95"
            ),
            make_alert(
                "SUSPICIOUS_REMOTE_PORT",
                "MEDIUM",
                remote_ip="10.0.22.96"
            ),
        ]

        incidents = self.correlator.correlate(alerts)

        self.assertEqual(len(incidents), 2)

    def test_different_ports_can_be_grouped(self):
        alerts = [
            make_alert(
                "REPEATED_CONNECTION",
                "LOW",
                remote_port=52511,
                local_port=22
            ),
            make_alert(
                "SUSPICIOUS_REMOTE_PORT",
                "MEDIUM",
                remote_port=4444,
                local_port=52511
            ),
        ]

        incidents = self.correlator.correlate(alerts)

        self.assertEqual(len(incidents), 1)
        self.assertEqual(incidents[0]["alert_count"], 2)

    def test_original_alert_evidence_preserved(self):
        alerts = [
            make_alert(
                "REPEATED_CONNECTION",
                "LOW",
                remote_port=52511,
                local_port=22
            ),
            make_alert(
                "SUSPICIOUS_REMOTE_PORT",
                "MEDIUM",
                remote_port=4444,
                local_port=52511
            ),
        ]

        incidents = self.correlator.correlate(alerts)

        original = incidents[0]["original_alerts"]

        self.assertEqual(len(original), 2)
        self.assertEqual(
            original[0]["details"]["pid"],
            8125
        )

    def test_all_distinct_ports_preserved(self):
        alerts = [
            make_alert(
                "REPEATED_CONNECTION",
                "LOW",
                remote_port=52511,
                local_port=22
            ),
            make_alert(
                "SUSPICIOUS_REMOTE_PORT",
                "MEDIUM",
                remote_port=4444,
                local_port=52511
            ),
        ]

        incidents = self.correlator.correlate(alerts)

        self.assertEqual(
            set(incidents[0]["remote_ports"]),
            {52511, 4444}
        )

        self.assertEqual(
            set(incidents[0]["local_ports"]),
            {22, 52511}
        )

    def test_no_automatic_attack_confirmation(self):
        alerts = [
            make_alert("SUSPICIOUS_REMOTE_PORT", "MEDIUM"),
            make_alert("REPEATED_CONNECTION", "LOW"),
        ]

        incidents = self.correlator.correlate(alerts)

        self.assertFalse(incidents[0]["attack_confirmed"])

    def test_empty_alert_list(self):
        incidents = self.correlator.correlate([])

        self.assertEqual(incidents, [])
        self.assertEqual(
            self.correlator.summary()["total_incidents"],
            0
        )

    def test_missing_required_field_rejected(self):
        alert = make_alert("REPEATED_CONNECTION", "LOW")
        del alert["simulation_step"]

        with self.assertRaises(ValueError):
            self.correlator.correlate([alert])

    def test_missing_details_rejected(self):
        alert = make_alert("REPEATED_CONNECTION", "LOW")
        del alert["details"]

        with self.assertRaises(ValueError):
            self.correlator.correlate([alert])

    def test_incident_csv_export(self):
        alerts = [
            make_alert("REPEATED_CONNECTION", "LOW"),
            make_alert("SUSPICIOUS_REMOTE_PORT", "MEDIUM"),
        ]

        self.correlator.correlate(alerts)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "incidents.csv"

            saved_path = self.correlator.save_csv(output_path)

            self.assertTrue(saved_path.exists())

            with saved_path.open(
                "r",
                encoding="utf-8"
            ) as file:
                content = file.read()

            self.assertIn("INC-000001", content)
            self.assertIn("SUSPICIOUS_REMOTE_PORT", content)

    def test_summary_statistics(self):
        alerts = [
            make_alert("REPEATED_CONNECTION", "LOW"),
            make_alert("SUSPICIOUS_REMOTE_PORT", "MEDIUM"),
            make_alert(
                "REPEATED_CONNECTION",
                "LOW",
                simulation_step=20
            ),
        ]

        self.correlator.correlate(alerts)
        summary = self.correlator.summary()

        self.assertEqual(summary["total_incidents"], 2)
        self.assertEqual(summary["total_original_alerts"], 3)
        self.assertEqual(summary["multi_alert_incidents"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
