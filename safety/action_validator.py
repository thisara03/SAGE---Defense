

from safety.safety_rules import (
    get_action_risk,
    is_action_allowed,
)


class ActionValidator:

    SUPPORTED_ACTIONS = {
        "SLEEP",
        "MONITOR",
        "ANALYSE",
        "REMOVE",
        "RESTORE",
        "DEPLOY_DECOY",
        "BLOCK_TRAFFIC",
        "ALLOW_TRAFFIC",
    }

    def validate(self, action_name, agent_name, action_space):

        # 1. Check whether the action is supported.
        if action_name not in self.SUPPORTED_ACTIONS:
            return False, "Unsupported action"

        # 2. Confirm that CAGE4 exposes this action.
        available_actions = action_space.get("action", {})

        if not any(
            action_class.__name__.upper() == action_name
            for action_class, available in available_actions.items()
            if available is True
        ):
            return False, "Action unavailable in CAGE4"

        # 3. Check whether the agent exists.
        agents = action_space.get("agent", {})

        if agents.get(agent_name) is not True:
            return False, "Unknown or unauthorized agent"

        # 4. Check action permission.
        if not is_action_allowed(action_name):
            return False, "Action blocked by safety policy"

        # 5. Check risk classification.
        risk = get_action_risk(action_name)

        if risk != "LOW":
            return False, "Action risk level is not permitted"

        # 6. Validate session for session-based actions.
        if action_name in ("MONITOR", "ANALYSE"):

            sessions = action_space.get("session", {})

            valid_sessions = [
                session_id
                for session_id, known in sessions.items()
                if known is True
            ]

            if not valid_sessions:
                return False, "No verified session available"

        # 7. Validate hostname for ANALYSE.
        if action_name == "ANALYSE":

            hostnames = action_space.get("hostname", {})

            valid_hostnames = [
                hostname
                for hostname, known in hostnames.items()
                if known is True
            ]

            if not valid_hostnames:
                return False, "No verified hostname available"

        return True, "Action approved"
