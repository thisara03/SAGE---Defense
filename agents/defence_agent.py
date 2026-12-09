
from datetime import datetime, timezone


class DefenceAgent:
    """
    SAGE-Defence Defence Agent.

    Converts investigation reports into defensive proposals.
    Never executes actions directly.
    """

    ALLOWED_ACTIONS = {
        "BLOCK_TRAFFIC",
        "MONITOR",
        "ANALYSE",
        "SLEEP"
    }

    VALID_CONFIDENCE = {"HIGH", "MEDIUM", "LOW"}
    VALID_SEVERITY = {"HIGH", "MEDIUM", "LOW"}

    def __init__(self):
        self.proposal_history = []

    def propose_action(self, investigation_report):

        if not isinstance(investigation_report, dict):
            raise TypeError(
                "Investigation report must be a dictionary"
            )

        required_fields = [
            "investigation_id",
            "source_alert",
            "confidence",
            "evidence_score",
            "evidence",
            "target"
        ]

        for field in required_fields:
            if field not in investigation_report:
                raise ValueError(
                    f"Missing investigation field: {field}"
                )

        source_alert = investigation_report["source_alert"]

        if not isinstance(source_alert, dict):
            raise ValueError("Invalid source alert")

        severity = source_alert.get("severity")
        confidence = investigation_report["confidence"]

        if severity not in self.VALID_SEVERITY:
            raise ValueError("Invalid alert severity")

        if confidence not in self.VALID_CONFIDENCE:
            raise ValueError("Invalid investigation confidence")

        evidence_score = investigation_report["evidence_score"]

        if (
            isinstance(evidence_score, bool)
            or not isinstance(evidence_score, (int, float))
            or not 0 <= evidence_score <= 100
        ):
            raise ValueError("Invalid evidence score")

        evidence = investigation_report["evidence"]

        if not isinstance(evidence, list):
            raise ValueError("Evidence must be a list")

        details = investigation_report["target"]

        if not isinstance(details, dict):
            raise ValueError("Invalid investigation target")

        # Conservative initial rule-based policy.
        if confidence == "HIGH" and severity == "HIGH":
            action = "BLOCK_TRAFFIC"
            risk = "HIGH"

        elif confidence == "HIGH" and severity == "MEDIUM":
            action = "MONITOR"
            risk = "LOW"

        elif confidence == "MEDIUM":
            action = "ANALYSE"
            risk = "LOW"

        else:
            action = "SLEEP"
            risk = "MINIMAL"

        if action not in self.ALLOWED_ACTIONS:
            raise ValueError("Unsupported defensive action")

        proposal = {
            "proposal_id": (
                f"DEF-{len(self.proposal_history) + 1:05d}"
            ),
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "investigation_id": investigation_report[
                "investigation_id"
            ],
            "proposed_action": action,
            "risk_level": risk,

            # Evidence forwarded for independent safety checks.
            "alert_severity": severity,
            "investigation_confidence": confidence,
            "evidence_score": evidence_score,
            "evidence": evidence,
            "source_event_type": source_alert.get("event_type"),

            "target": {
                "hostname": details.get("hostname"),
                "remote_ip": details.get("remote_ip"),
                "remote_port": details.get("remote_port")
            },

            "requires_safety_approval": True,
            "execution_status": "NOT_EXECUTED",

            "reason": (
                f"Action proposed based on {confidence} "
                f"investigation confidence and {severity} "
                f"alert severity."
            )
        }

        self.proposal_history.append(proposal)

        return proposal

    def reset(self):
        self.proposal_history.clear()
