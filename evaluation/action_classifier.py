
class RedActionClassifier:
    """
    Classifies CAGE4 Red actions for evaluation.

    Classification describes the action type, not whether
    an attack succeeded or a host was compromised.
    """

    ACTION_CATEGORIES = {
        "DiscoverRemoteSystems": "RECONNAISSANCE",
        "AggressiveServiceDiscovery": "RECONNAISSANCE",
        "StealthServiceDiscovery": "RECONNAISSANCE",
        "DiscoverDeception": "DECEPTION_DISCOVERY",
        "ExploitRemoteService": "EXPLOITATION",
        "PrivilegeEscalate": "PRIVILEGE_ESCALATION",
        "DegradeServices": "SERVICE_DEGRADATION",
        "Impact": "IMPACT",
    }

    @classmethod
    def classify(cls, action_name):
        return cls.ACTION_CATEGORIES.get(
            action_name,
            "OTHER"
        )

    @classmethod
    def is_security_compromise_action(cls, action_name):
        return cls.classify(action_name) in {
            "EXPLOITATION",
            "PRIVILEGE_ESCALATION",
            "SERVICE_DEGRADATION",
            "IMPACT",
        }
