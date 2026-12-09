
from safety.safety_governor import SafetyGovernor


def create_proposal(
    proposal_id="DEF-00001",
    action="MONITOR",
    risk="LOW",
    hostname="test_host",
    remote_ip="10.0.22.188",
    remote_port=5555,
    severity="MEDIUM",
    confidence="HIGH",
    evidence=None,
    evidence_score=100
):
    if evidence is None:
        evidence = [
            {"evidence_type": "HOST_FOUND", "observed": True},
            {"evidence_type": "PROCESS_MATCH", "observed": True},
            {"evidence_type": "CONNECTION_MATCH", "observed": True}
        ]

    return {
        "proposal_id": proposal_id,
        "investigation_id": "INV-00001",
        "proposed_action": action,
        "risk_level": risk,
        "target": {
            "hostname": hostname,
            "remote_ip": remote_ip,
            "remote_port": remote_port
        },
        "requires_safety_approval": True,
        "execution_status": "NOT_EXECUTED",
        "alert_severity": severity,
        "investigation_confidence": confidence,
        "evidence_score": evidence_score,
        "evidence": evidence,
        "source_event_type": "SUSPICIOUS_REMOTE_PORT"
    }


def test_valid_monitor():
    governor = SafetyGovernor()

    decision = governor.evaluate_proposal(
        create_proposal()
    )

    assert decision["decision"] == "APPROVED"
    assert decision["approved"] is True

    print("PASS: Valid MONITOR proposal approved")


def test_block_traffic_rejected_by_global_policy():
    governor = SafetyGovernor()

    proposal = create_proposal(
        action="BLOCK_TRAFFIC",
        risk="HIGH",
        severity="HIGH",
        confidence="HIGH"
    )

    decision = governor.evaluate_proposal(proposal)

    assert decision["decision"] == "REJECTED"
    assert decision["approved"] is False
    assert decision["execution_authorised"] is False
    assert decision["execution_mode"] == "SIMULATION_ONLY"

    assert any(
        "global safety policy" in reason
        for reason in decision["reasons"]
    )

    print("PASS: BLOCK_TRAFFIC rejected by global safety policy")


def test_missing_hostname():
    governor = SafetyGovernor()

    decision = governor.evaluate_proposal(
        create_proposal(hostname="")
    )

    assert decision["decision"] == "REJECTED"

    print("PASS: Missing hostname rejected")


def test_invalid_ip():
    governor = SafetyGovernor()

    proposal = create_proposal(
        action="BLOCK_TRAFFIC",
        risk="HIGH",
        severity="HIGH",
        remote_ip="999.999.999.999"
    )

    decision = governor.evaluate_proposal(proposal)

    assert decision["decision"] == "REJECTED"

    print("PASS: Invalid IP address rejected")


def test_invalid_port():
    governor = SafetyGovernor()

    proposal = create_proposal(
        action="BLOCK_TRAFFIC",
        risk="HIGH",
        severity="HIGH",
        remote_port=70000
    )

    decision = governor.evaluate_proposal(proposal)

    assert decision["decision"] == "REJECTED"

    print("PASS: Invalid port rejected")


def test_approval_not_requested():
    governor = SafetyGovernor()

    proposal = create_proposal()
    proposal["requires_safety_approval"] = False

    decision = governor.evaluate_proposal(proposal)

    assert decision["decision"] == "REJECTED"

    print("PASS: Missing safety approval request rejected")


def test_tampered_risk():
    governor = SafetyGovernor()

    proposal = create_proposal(
        action="BLOCK_TRAFFIC",
        risk="LOW",
        severity="HIGH"
    )

    decision = governor.evaluate_proposal(proposal)

    assert decision["decision"] == "REJECTED"

    print("PASS: Incorrect risk classification rejected")


def test_already_executed_proposal():
    governor = SafetyGovernor()

    proposal = create_proposal()
    proposal["execution_status"] = "EXECUTED"

    decision = governor.evaluate_proposal(proposal)

    assert decision["decision"] == "REJECTED"

    print("PASS: Already executed proposal rejected")


def test_approval_does_not_authorise_execution():
    governor = SafetyGovernor()

    decision = governor.evaluate_proposal(
        create_proposal()
    )

    assert decision["approved"] is True
    assert decision["execution_authorised"] is False
    assert decision["execution_mode"] == "SIMULATION_ONLY"

    print("PASS: Approval does not authorise execution")


def test_incomplete_evidence_rejected():
    governor = SafetyGovernor()

    evidence = [
        {"evidence_type": "HOST_FOUND", "observed": True},
        {"evidence_type": "PROCESS_MATCH", "observed": True}
    ]

    proposal = create_proposal(
        action="BLOCK_TRAFFIC",
        risk="HIGH",
        severity="HIGH",
        evidence=evidence,
        evidence_score=60
    )

    decision = governor.evaluate_proposal(proposal)

    assert decision["decision"] == "REJECTED"

    print("PASS: Incomplete evidence rejected for BLOCK_TRAFFIC")


def test_evidence_score_tampering():
    governor = SafetyGovernor()

    proposal = create_proposal(
        evidence_score=50
    )

    decision = governor.evaluate_proposal(proposal)

    assert decision["decision"] == "REJECTED"

    print("PASS: Tampered evidence score rejected")


def test_duplicate_proposal():
    governor = SafetyGovernor()

    first = governor.evaluate_proposal(
        create_proposal(proposal_id="DEF-00001")
    )

    second = governor.evaluate_proposal(
        create_proposal(proposal_id="DEF-00001")
    )

    assert first["decision"] == "APPROVED"
    assert second["decision"] == "REJECTED"

    print("PASS: Duplicate proposal rejected")


def test_audit_log():
    governor = SafetyGovernor()

    governor.evaluate_proposal(
        create_proposal(proposal_id="DEF-00001")
    )

    governor.evaluate_proposal(
        create_proposal(
            proposal_id="DEF-00002",
            hostname=""
        )
    )

    assert len(governor.audit_log) == 2

    governor.reset()

    assert len(governor.audit_log) == 0
    assert len(governor.processed_proposal_ids) == 0

    print("PASS: Audit logging and reset")


if __name__ == "__main__":

    test_valid_monitor()
    test_block_traffic_rejected_by_global_policy()
    test_missing_hostname()
    test_invalid_ip()
    test_invalid_port()
    test_approval_not_requested()
    test_tampered_risk()
    test_already_executed_proposal()
    test_approval_does_not_authorise_execution()
    test_incomplete_evidence_rejected()
    test_evidence_score_tampering()
    test_duplicate_proposal()
    test_audit_log()

    print("\nAll Safety Governor tests passed.")
