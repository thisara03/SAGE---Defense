
from datetime import datetime, timezone

from agents.detection_agent import DetectionAgent
from agents.investigation_agent import InvestigationAgent


def create_cyborg_style_observation():
    return {
        "test_host": {
            "System info": {
                "Hostname": "test_host"
            },
            "Processes": [
                {
                    "PID": 8086,
                    "username": "ubuntu",
                    "Connections": [
                        {
                            "local_address": "10.0.22.174",
                            "local_port": 4444,
                            "remote_address": "10.0.22.188",
                            "remote_port": 5555
                        }
                    ]
                }
            ]
        }
    }


def main():

    print("\n========== SAGE-DEFENCE AGENT PIPELINE ==========")

    detection_agent = DetectionAgent()
    investigation_agent = InvestigationAgent()

    observation = create_cyborg_style_observation()

    # Step 1: Detection
    print("\n[1] Detection Agent")

    alerts = detection_agent.analyse_observation(
        observation,
        agent_name="blue_agent_0",
        current_time=datetime(
            2026, 11, 29, 18, 0, 0,
            tzinfo=timezone.utc
        )
    )

    assert alerts, "Detection Agent did not generate an alert"

    alert = alerts[0]

    print("Alert generated:", alert["event_type"])
    print("Severity:", alert["severity"])

    # Step 2: Investigation
    print("\n[2] Investigation Agent")

    report = investigation_agent.investigate(
        alert,
        observation
    )

    print("Investigation ID:", report["investigation_id"])
    print("Evidence score:", report["evidence_score"])
    print("Confidence:", report["confidence"])

    # Step 3: Verify pipeline
    print("\n[3] Pipeline validation")

    assert report["evidence_score"] == 100
    assert report["confidence"] == "HIGH"

    evidence_types = {
        item["evidence_type"]
        for item in report["evidence"]
    }

    assert "HOST_FOUND" in evidence_types
    assert "PROCESS_MATCH" in evidence_types
    assert "CONNECTION_MATCH" in evidence_types

    print("[PASS] Detection generated an alert")
    print("[PASS] Investigation correlated the evidence")
    print("[PASS] Investigation report generated")

    print("\nSAGE-DEFENCE PIPELINE TEST PASSED")


if __name__ == "__main__":
    main()
