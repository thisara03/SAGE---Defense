
class SafetyGovernor:

    def validate(self, risk, action):

        print("\n[Safety Governor]")
        print("Checking proposed action:", action)

        if action == "SIMULATE IP BLOCKING" and risk == "HIGH":
            decision = "APPROVED"

        elif action == "INCREASE MONITORING" and risk == "MEDIUM":
            decision = "APPROVED"

        elif action == "ALLOW NORMAL ACTIVITY" and risk == "LOW":
            decision = "APPROVED"

        else:
            decision = "REJECTED"

        print("Safety Decision:", decision)

        return decision


# Test the Safety Governor

governor = SafetyGovernor()

governor.validate("HIGH", "SIMULATE IP BLOCKING")
governor.validate("MEDIUM", "INCREASE MONITORING")
governor.validate("LOW", "SIMULATE IP BLOCKING")
