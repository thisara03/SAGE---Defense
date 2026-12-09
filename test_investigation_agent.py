
from agents.detection_agent import DetectionAgent
from agents.investigation_agent import InvestigationAgent


def create_observation(remote_port=5555):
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


def create_alert():
    detector = DetectionAgent()

    alerts = detector.analyse_observation(
        create_observation(),
        agent_name="blue_agent_0"
    )

    assert len(alerts) == 1
    return alerts[0]


def test_complete_evidence():
    investigator = InvestigationAgent()
    alert = create_alert()

    report = investigator.investigate(
        alert,
        create_observation()
    )

    assert report["evidence_score"] == 100
    assert report["confidence"] == "HIGH"

    evidence_types = {
        item["evidence_type"]
        for item in report["evidence"]
    }

    assert "HOST_FOUND" in evidence_types
    assert "PROCESS_MATCH" in evidence_types
    assert "CONNECTION_MATCH" in evidence_types

    print("PASS: Complete evidence investigation")


def test_partial_evidence():
    investigator = InvestigationAgent()
    alert = create_alert()

    # Host exists, but remote port does not match.
    report = investigator.investigate(
        alert,
        create_observation(remote_port=443)
    )

    assert report["evidence_score"] == 60
    assert report["confidence"] == "MEDIUM"

    print("PASS: Partial evidence investigation")


def test_missing_host():
    investigator = InvestigationAgent()
    alert = create_alert()

    observation = {
        "different_host": {
            "System info": {
                "Hostname": "different_host"
            },
            "Processes": []
        }
    }

    report = investigator.investigate(
        alert,
        observation
    )

    assert report["evidence_score"] == 0
    assert report["confidence"] == "LOW"

    print("PASS: Missing host investigation")


def test_invalid_alert():
    investigator = InvestigationAgent()

    invalid_alert = {
        "severity": "MEDIUM"
    }

    try:
        investigator.investigate(
            invalid_alert,
            create_observation()
        )
    except ValueError:
        print("PASS: Invalid alert rejected")
    else:
        raise AssertionError(
            "Invalid alert should raise ValueError"
        )


def test_investigation_history():
    investigator = InvestigationAgent()
    alert = create_alert()

    investigator.investigate(alert, create_observation())
    investigator.investigate(alert, create_observation())

    assert len(investigator.investigation_history) == 2

    investigator.reset()

    assert len(investigator.investigation_history) == 0

    print("PASS: Investigation history and reset")


if __name__ == "__main__":
    test_complete_evidence()
    test_partial_evidence()
    test_missing_host()
    test_invalid_alert()
    test_investigation_history()

    print("\nAll Investigation Agent tests passed.")
