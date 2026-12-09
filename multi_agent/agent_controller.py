
from detection_agent import DetectionAgent
from investigation_agent import InvestigationAgent
from defence_agent import DefenceAgent
from safety_governor import SafetyGovernor


# Initialize all agents
detection = DetectionAgent()
investigation = InvestigationAgent()
defence = DefenceAgent()
governor = SafetyGovernor()


events = [
    {"ip": "192.168.1.10", "failed_logins": 2},
    {"ip": "192.168.1.20", "failed_logins": 15},
    {"ip": "192.168.1.30", "failed_logins": 12}
]


print("\n===== SAGE-Defence Integrated System =====")

for event in events:

    print("\n--------------------------------")

    # Step 1: Detection
    result = detection.detect(event)

    # Step 2: Investigation
    risk = investigation.investigate(event, result)

    # Step 3: Defence proposal
    action = defence.respond(event["ip"], risk)

    # Step 4: Safety validation
    decision = governor.validate(risk, action)

    # Step 5: Simulated enforcement
    if decision == "APPROVED":
        print("\n[Enforcement]")
        print("Executing simulated action:", action)

    else:
        print("\n[Enforcement]")
        print("Action rejected. No action executed.")

print("\n===== SAGE-Defence Completed =====")
