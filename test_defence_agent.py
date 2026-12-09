
from agents.defence_agent import DefenceAgent


def create_report(confidence, severity):

    evidence_scores = {
        "HIGH": 100,
        "MEDIUM": 60,
        "LOW": 30
    }

    return {
        "investigation_id": "INV-00001",
        "source_alert": {
            "event_type": "SUSPICIOUS_REMOTE_PORT",
            "severity": severity
        },
        "confidence": confidence,
        "evidence_score": evidence_scores.get(confidence, 30),
        "evidence": [
            {
                "evidence_type": "HOST_FOUND",
                "description": "Test host found",
                "observed": True
            },
            {
                "evidence_type": "PROCESS_MATCH",
                "description": "Test process matched",
                "observed": True
            },
            {
                "evidence_type": "CONNECTION_MATCH",
                "description": "Test connection matched",
                "observed": True
            }
        ],
        "target": {
            "hostname": "test_host",
            "remote_ip": "10.0.22.188",
            "remote_port": 5555
        }
    }


def test_high_confidence_high_severity():
    agent = DefenceAgent()
    proposal = agent.propose_action(create_report("HIGH", "HIGH"))
    assert proposal["proposed_action"] == "BLOCK_TRAFFIC"
    assert proposal["risk_level"] == "HIGH"
    print("PASS: HIGH confidence + HIGH severity")


def test_high_confidence_medium_severity():
    agent = DefenceAgent()
    proposal = agent.propose_action(create_report("HIGH", "MEDIUM"))
    assert proposal["proposed_action"] == "MONITOR"
    assert proposal["risk_level"] == "LOW"
    print("PASS: HIGH confidence + MEDIUM severity")


def test_medium_confidence():
    agent = DefenceAgent()
    proposal = agent.propose_action(create_report("MEDIUM", "HIGH"))
    assert proposal["proposed_action"] == "ANALYSE"
    print("PASS: MEDIUM confidence")


def test_low_confidence():
    agent = DefenceAgent()
    proposal = agent.propose_action(create_report("LOW", "HIGH"))
    assert proposal["proposed_action"] == "SLEEP"
    print("PASS: LOW confidence")


def test_safety_approval_required():
    agent = DefenceAgent()
    proposal = agent.propose_action(create_report("HIGH", "HIGH"))
    assert proposal["requires_safety_approval"] is True
    print("PASS: Safety approval is required")


def test_no_direct_execution():
    agent = DefenceAgent()
    proposal = agent.propose_action(create_report("HIGH", "HIGH"))
    assert proposal["execution_status"] == "NOT_EXECUTED"
    print("PASS: Defence Agent does not execute actions")


def test_invalid_report():
    agent = DefenceAgent()

    try:
        agent.propose_action({"confidence": "HIGH"})
    except ValueError:
        print("PASS: Invalid investigation report rejected")
    else:
        raise AssertionError("Invalid report should raise ValueError")


def test_invalid_confidence():
    agent = DefenceAgent()

    try:
        agent.propose_action(create_report("INVALID", "HIGH"))
    except ValueError:
        print("PASS: Invalid confidence rejected")
    else:
        raise AssertionError("Invalid confidence should be rejected")


def test_invalid_severity():
    agent = DefenceAgent()

    try:
        agent.propose_action(create_report("HIGH", "INVALID"))
    except ValueError:
        print("PASS: Invalid severity rejected")
    else:
        raise AssertionError("Invalid severity should be rejected")


def test_evidence_forwarding():
    agent = DefenceAgent()
    report = create_report("HIGH", "HIGH")
    proposal = agent.propose_action(report)

    assert proposal["evidence_score"] == report["evidence_score"]
    assert proposal["evidence"] == report["evidence"]
    assert proposal["alert_severity"] == "HIGH"
    assert proposal["investigation_confidence"] == "HIGH"

    print("PASS: Investigation evidence forwarded")


def test_proposal_history_and_reset():
    agent = DefenceAgent()
    agent.propose_action(create_report("HIGH", "MEDIUM"))

    assert len(agent.proposal_history) == 1

    agent.reset()

    assert len(agent.proposal_history) == 0
    print("PASS: Proposal history and reset")


if __name__ == "__main__":
    test_high_confidence_high_severity()
    test_high_confidence_medium_severity()
    test_medium_confidence()
    test_low_confidence()
    test_safety_approval_required()
    test_no_direct_execution()
    test_invalid_report()
    test_invalid_confidence()
    test_invalid_severity()
    test_evidence_forwarding()
    test_proposal_history_and_reset()

    print("\nAll Defence Agent tests passed.")
