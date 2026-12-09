
class InvestigationAgent:

    def investigate(self, event, detection_result):

        ip = event["ip"]
        attempts = event["failed_logins"]

        print("\n[Investigation Agent]")
        print("Investigating IP:", ip)

        if detection_result == "SUSPICIOUS":

            if attempts >= 15:
                risk = "HIGH"

            else:
                risk = "MEDIUM"

        else:
            risk = "LOW"

        print("Risk Assessment:", risk)

        return risk


# Test the Investigation Agent

agent = InvestigationAgent()

test_events = [
    {"ip": "192.168.1.10", "failed_logins": 2},
    {"ip": "192.168.1.20", "failed_logins": 15},
    {"ip": "192.168.1.30", "failed_logins": 12}
]

for event in test_events:

    if event["failed_logins"] >= 10:
        detection = "SUSPICIOUS"
    else:
        detection = "NORMAL"

    agent.investigate(event, detection)
