
class DetectionAgent:

    def detect(self, event):

        ip = event["ip"]
        failed_logins = event["failed_logins"]

        print("\n[Detection Agent]")
        print("Checking IP:", ip)

        if failed_logins >= 10:
            result = "SUSPICIOUS"
        else:
            result = "NORMAL"

        print("Detection Result:", result)

        return result


# Test the Detection Agent

agent = DetectionAgent()

events = [
    {"ip": "192.168.1.10", "failed_logins": 2},
    {"ip": "192.168.1.20", "failed_logins": 15},
    {"ip": "192.168.1.30", "failed_logins": 4}
]

for event in events:
    agent.detect(event)
