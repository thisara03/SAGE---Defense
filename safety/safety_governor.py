
from datetime import datetime, timezone
import ipaddress

from safety.safety_rules import (
    ALLOWED_ACTIONS,
    get_action_risk,
    is_action_allowed,
)


class SafetyGovernor:
    """
    SAGE-Defence Safety Governor.

    Independently validates defensive proposals using
    investigation evidence and the central safety policy.

    Execution is restricted to simulation-only mode.
    """

    ALLOWED_ACTIONS = ALLOWED_ACTIONS

    ALLOWED_RISKS = {
        action: get_action_risk(action)
        for action in ALLOWED_ACTIONS
    }

    VALID_SEVERITIES = {"HIGH", "MEDIUM", "LOW"}
    VALID_CONFIDENCES = {"HIGH", "MEDIUM", "LOW"}

    REQUIRED_EVIDENCE = {
        "HOST_FOUND": 30,
        "PROCESS_MATCH": 30,
        "CONNECTION_MATCH": 40,
    }

    def __init__(self):
        self.audit_log = []
        self.processed_proposal_ids = set()

    @staticmethod
    def _valid_ip(value):
        try:
            return str(ipaddress.ip_address(str(value)))
        except (ValueError, TypeError):
            return None

    @classmethod
    def calculate_evidence_score(cls, evidence):
        if not isinstance(evidence, list):
            return 0

        observed_types = set()

        for item in evidence:
            if not isinstance(item, dict):
                continue

            evidence_type = item.get("evidence_type")

            if (
                isinstance(evidence_type, str)
                and evidence_type in cls.REQUIRED_EVIDENCE
                and item.get("observed") is True
            ):
                observed_types.add(evidence_type)

        return sum(
            cls.REQUIRED_EVIDENCE[item]
            for item in observed_types
        )

    def evaluate_proposal(self, proposal):

        if not isinstance(proposal, dict):
            raise TypeError("Proposal must be a dictionary")

        reasons = []

        required_fields = [
            "proposal_id",
            "investigation_id",
            "proposed_action",
            "risk_level",
            "target",
            "requires_safety_approval",
            "execution_status",
            "alert_severity",
            "investigation_confidence",
            "evidence_score",
            "evidence",
            "source_event_type",
        ]

        # 1. Validate required fields.
        for field in required_fields:
            if field not in proposal:
                reasons.append(f"Missing field: {field}")

        # 2. Validate proposal ID.
        proposal_id = proposal.get("proposal_id")

        if not isinstance(proposal_id, str) or not proposal_id.strip():
            reasons.append("Invalid proposal ID")

        elif proposal_id in self.processed_proposal_ids:
            reasons.append("Duplicate proposal ID")

        # 3. Validate action against the central safety policy.
        action = proposal.get("proposed_action")

        if not isinstance(action, str):
            reasons.append("Invalid action name")

        elif not is_action_allowed(action):
            reasons.append(
                "Action is not permitted by the global safety policy"
            )

        # 4. Validate risk classification.
        expected_risk = (
            get_action_risk(action)
            if isinstance(action, str)
            else "UNKNOWN"
        )

        if expected_risk == "UNKNOWN":
            reasons.append("Unknown action risk classification")

        elif proposal.get("risk_level") != expected_risk:
            reasons.append("Risk classification mismatch")

        # 5. Validate safety approval requirement.
        if proposal.get("requires_safety_approval") is not True:
            reasons.append("Safety approval was not requested")

        # 6. Prevent already-executed proposals from being approved.
        if proposal.get("execution_status") != "NOT_EXECUTED":
            reasons.append("Proposal is not in an unexecuted state")

        # 7. Validate severity and confidence.
        severity = proposal.get("alert_severity")
        confidence = proposal.get("investigation_confidence")

        if severity not in self.VALID_SEVERITIES:
            reasons.append("Invalid alert severity")

        if confidence not in self.VALID_CONFIDENCES:
            reasons.append("Invalid investigation confidence")

        # 8. Independently calculate investigation evidence.
        evidence = proposal.get("evidence")

        calculated_score = self.calculate_evidence_score(evidence)

        supplied_score = proposal.get("evidence_score")

        if (
            isinstance(supplied_score, bool)
            or not isinstance(supplied_score, (int, float))
            or supplied_score != calculated_score
        ):
            reasons.append("Investigation evidence score mismatch")

        # 9. Apply additional requirements for BLOCK_TRAFFIC.
        # This action remains prohibited by the initial global policy.
        if action == "BLOCK_TRAFFIC":

            if severity != "HIGH":
                reasons.append(
                    "BLOCK_TRAFFIC requires HIGH alert severity"
                )

            if confidence != "HIGH":
                reasons.append(
                    "BLOCK_TRAFFIC requires HIGH investigation confidence"
                )

            if calculated_score != 100:
                reasons.append(
                    "BLOCK_TRAFFIC requires complete investigation evidence"
                )

        # 10. Validate target information.
        target = proposal.get("target")

        if not isinstance(target, dict):
            reasons.append("Invalid target structure")
            target = {}

        hostname = target.get("hostname")

        if not isinstance(hostname, str) or not hostname.strip():
            reasons.append("Missing or invalid hostname")

        # 11. Validate blocking target details.
        if action == "BLOCK_TRAFFIC":

            if self._valid_ip(target.get("remote_ip")) is None:
                reasons.append(
                    "BLOCK_TRAFFIC requires a valid IP address"
                )

            remote_port = target.get("remote_port")

            if (
                isinstance(remote_port, bool)
                or not isinstance(remote_port, int)
                or not 1 <= remote_port <= 65535
            ):
                reasons.append(
                    "BLOCK_TRAFFIC requires a valid remote port"
                )

        # 12. Generate safety decision.
        approved = len(reasons) == 0

        # Record every valid proposal ID, including rejected proposals.
        if isinstance(proposal_id, str) and proposal_id.strip():
            self.processed_proposal_ids.add(proposal_id)

        decision = {
            "decision_id": f"SAFE-{len(self.audit_log) + 1:05d}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "proposal_id": proposal_id,
            "proposed_action": action,
            "decision": "APPROVED" if approved else "REJECTED",
            "approved": approved,
            "reasons": reasons,
            "calculated_evidence_score": calculated_score,
            "execution_mode": "SIMULATION_ONLY",
            "execution_authorised": False,
        }

        # 13. Maintain audit history.
        self.audit_log.append(decision)

        return decision

    def reset(self):
        """Clear audit history and processed proposal IDs."""
        self.audit_log.clear()
        self.processed_proposal_ids.clear()
