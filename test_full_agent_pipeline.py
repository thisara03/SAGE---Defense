
from datetime import datetime, timezone

from agents.detection_agent import DetectionAgent
from agents.investigation_agent import InvestigationAgent
from agents.defence_agent import DefenceAgent
from safety.safety_governor import SafetyGovernor


def create_observation():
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


def run_pipeline():

    print("\n========== SAGE-DEFENCE FULL AGENT PIPELINE ==========")

    detection = DetectionAgent()
    investigation = InvestigationAgent()
    defence = DefenceAgent()
    safety = SafetyGovernor()

    observation = create_observation()

    # 1. Detection
    print("\n[1] DETECTION")

    alerts = detection.analyse_observation(
        observation,
        agent_name="blue_agent_0",
        current_time=datetime(
            2026, 11, 29, 18, 0, 0,
            tzinfo=timezone.utc
        )
    )

    assert alerts, "No alert generated"

    alert = alerts[0]

    print("Alert:", alert["event_type"])
    print("Severity:", alert["severity"])

    # 2. Investigation
    print("\n[2] INVESTIGATION")

    report = investigation.investigate(
        alert,
        observation
    )

    print("Investigation ID:", report["investigation_id"])
    print("Evidence score:", report["evidence_score"])
    print("Confidence:", report["confidence"])

    # 3. Defence proposal
    print("\n[3] DEFENCE")

    proposal = defence.propose_action(report)

    print("Proposal ID:", proposal["proposal_id"])
    print("Proposed action:", proposal["proposed_action"])
    print("Risk:", proposal["risk_level"])
    print("Execution status:", proposal["execution_status"])

    assert proposal["execution_status"] == "NOT_EXECUTED"
    assert proposal["requires_safety_approval"] is True

    # 4. Safety evaluation
    print("\n[4] SAFETY GOVERNOR")

    decision = safety.evaluate_proposal(proposal)

    print("Decision:", decision["decision"])
    print("Reasons:", decision["reasons"])
    print("Execution authorised:", decision["execution_authorised"])

    assert decision["decision"] == "APPROVED"
    assert decision["execution_authorised"] is False

    # 5. Audit validation
    print("\n[5] AUDIT VALIDATION")

    assert len(detection.alert_history) == 1
    assert len(investigation.investigation_history) == 1
    assert len(defence.proposal_history) == 1
    assert len(safety.audit_log) == 1

    print("[PASS] Detection alert recorded")
    print("[PASS] Investigation report recorded")
    print("[PASS] Defence proposal recorded")
    print("[PASS] Safety decision recorded")
    print("[PASS] No real action executed")

    print("\nFULL AGENT PIPELINE TEST PASSED")


if __name__ == "__main__":
    run_pipeline()
