
from CybORG.Simulator.Actions.AbstractActions import (
    Analyse,
    Monitor,
)
from CybORG.Simulator.Actions.Action import Sleep

from safety.action_validator import ActionValidator


class ActionDecoder:

    ACTION_MAP = {
        "SLEEP": "SLEEP",
        "MONITOR": "MONITOR",
        "ANALYSE": "ANALYSE",
        "REMOVE": "REMOVE",
        "RESTORE": "RESTORE",
        "DEPLOY_DECOY": "DEPLOY_DECOY",
        "BLOCK_TRAFFIC": "BLOCK_TRAFFIC",
        "ALLOW_TRAFFIC": "ALLOW_TRAFFIC",
    }

    def __init__(self):
        self.validator = ActionValidator()

    def decode(self, action_name, observation, action_space):

        agent_mapping = action_space.get("agent", {})

        valid_agents = [
            name for name, known in agent_mapping.items()
            if known is True
        ]

        if not valid_agents:
            return Sleep(), "SLEEP"

        agent_name = valid_agents[0]

        approved, reason = self.validator.validate(
            action_name,
            agent_name,
            action_space
        )

        if not approved:
            print(f"[SAFETY] Rejected {action_name}: {reason}")
            return Sleep(), "SLEEP"

        if action_name == "SLEEP":
            return Sleep(), "SLEEP"

        sessions = action_space.get("session", {})

        valid_sessions = [
            sid for sid, known in sessions.items()
            if known is True
        ]

        if not valid_sessions:
            return Sleep(), "SLEEP"

        session_id = valid_sessions[0]

        if action_name == "MONITOR":
            return Monitor(
                session=session_id,
                agent=agent_name
            ), "MONITOR"

        if action_name == "ANALYSE":
            hostname = self._get_known_hostname(action_space)

            if hostname is None:
                return Sleep(), "SLEEP"

            return Analyse(
                session=session_id,
                agent=agent_name,
                hostname=hostname
            ), "ANALYSE"

        # High-risk actions remain disabled.
        return Sleep(), "SLEEP"

    @staticmethod
    def _get_known_hostname(action_space):

        hostnames = action_space.get("hostname", {})

        for hostname, known in hostnames.items():
            if known is True:
                return hostname

        return None
