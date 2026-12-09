
# SAGE-Defence: Initial Safety Rules

ACTION_RISK_LEVELS = {
    "SLEEP": "LOW",
    "MONITOR": "LOW",
    "ANALYSE": "LOW",
    "REMOVE": "HIGH",
    "RESTORE": "CRITICAL",
    "DEPLOY_DECOY": "MEDIUM",
    "BLOCK_TRAFFIC": "HIGH",
    "ALLOW_TRAFFIC": "HIGH",
}

# Only non-disruptive actions are initially permitted.
ALLOWED_ACTIONS = {
    "SLEEP",
    "MONITOR",
    "ANALYSE",
}


def get_action_risk(action_name):
    return ACTION_RISK_LEVELS.get(
        action_name,
        "UNKNOWN"
    )


def is_action_allowed(action_name):
    return action_name in ALLOWED_ACTIONS
