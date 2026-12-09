
print("===== SAGE-Defence Automated Response =====")

threats = [
    {"ip": "192.168.1.20", "risk": "HIGH"},
    {"ip": "192.168.1.40", "risk": "HIGH"},
    {"ip": "192.168.1.50", "risk": "LOW"}
]

for threat in threats:

    ip = threat["ip"]
    risk = threat["risk"]

    print("\nDetected IP:", ip)
    print("Risk level:", risk)

    if risk == "HIGH":
        print("DEFENCE ACTION: Simulated IP blocking")
        print("Status: Threat contained")

    else:
        print("DEFENCE ACTION: Continue monitoring")
        print("Status: No blocking required")

print("\n===== Response Completed =====")
