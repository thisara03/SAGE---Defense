
from datetime import datetime, timedelta, timezone

from agents.detection_agent import DetectionAgent


def create_observation(remote_port):
    return {
        "test_host": {
            "System info": {
                "Hostname": "test_host"
            },
            "Processes": [
                {
                    "PID": 8086,
                    "Connections": [
                        {
                            "local_address": "10.0.22.174",
                            "local_port": 4444,
                            "remote_address": "10.0.22.188",
                            "remote_port": remote_port
                        }
                    ]
                }
            ]
        }
    }


def test_suspicious_port_detection():
    detector = DetectionAgent()

    alerts = detector.analyse_observation(
        create_observation(4444),
        agent_name="blue_agent_0"
    )

    assert len(alerts) == 1
    assert alerts[0]["event_type"] == "SUSPICIOUS_REMOTE_PORT"
    assert alerts[0]["severity"] == "MEDIUM"

    print("PASS: Suspicious port detection")


def test_normal_port():
    detector = DetectionAgent()

    alerts = detector.analyse_observation(
        create_observation(443),
        agent_name="blue_agent_0"
    )

    assert len(alerts) == 0

    print("PASS: Normal connection does not trigger an alert")


def test_repeated_connection_detection():
    detector = DetectionAgent()
    start = datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc)

    alerts = []

    for i in range(5):
        alerts = detector.analyse_observation(
            create_observation(443),
            agent_name="blue_agent_0",
            current_time=start + timedelta(seconds=i)
        )

    assert len(alerts) == 1
    assert alerts[0]["event_type"] == "REPEATED_CONNECTION"
    assert alerts[0]["severity"] == "LOW"
    assert alerts[0]["details"]["observations_in_window"] == 5

    print("PASS: Repeated connection detection")


def test_suspicious_repeated_connection():
    detector = DetectionAgent()
    start = datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc)

    for i in range(5):
        alerts = detector.analyse_observation(
            create_observation(4444),
            agent_name="blue_agent_0",
            current_time=start + timedelta(seconds=i)
        )

    high_alerts = [
        alert for alert in detector.alert_history
        if alert["event_type"] == "SUSPICIOUS_REPEATED_CONNECTION"
    ]

    assert len(high_alerts) == 1
    assert high_alerts[0]["severity"] == "HIGH"

    print("PASS: Combined indicators produce HIGH severity")


def test_duplicate_alert_suppression():
    detector = DetectionAgent()
    start = datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc)

    for i in range(7):
        detector.analyse_observation(
            create_observation(4444),
            agent_name="blue_agent_0",
            current_time=start + timedelta(seconds=i)
        )

    high_alerts = [
        alert for alert in detector.alert_history
        if alert["event_type"] == "SUSPICIOUS_REPEATED_CONNECTION"
    ]

    assert len(high_alerts) == 1

    print("PASS: Duplicate HIGH alerts are suppressed")


def test_time_window_expiration():
    detector = DetectionAgent()
    start = datetime(2026, 11, 29, 12, 0, tzinfo=timezone.utc)

    # Four observations inside the initial time window.
    for i in range(4):
        detector.analyse_observation(
            create_observation(443),
            current_time=start + timedelta(seconds=i)
        )

    # The next observation arrives after the 60-second window.
    alerts = detector.analyse_observation(
        create_observation(443),
        current_time=start + timedelta(seconds=64)
    )

    assert len(alerts) == 0
    assert detector.connection_history[
        ("test_host", "10.0.22.188", 443)
    ] == [start + timedelta(seconds=64)]

    print("PASS: Expired observations are removed")


if __name__ == "__main__":
    test_suspicious_port_detection()
    test_normal_port()
    test_repeated_connection_detection()
    test_suspicious_repeated_connection()
    test_duplicate_alert_suppression()
    test_time_window_expiration()

    print("\nAll Detection Agent tests passed.")

