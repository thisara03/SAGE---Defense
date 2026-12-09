
class DefenceAgent:

    def respond(self, ip, risk):

        print("\n[Defence Agent]")
        print("Responding to IP:", ip)
        print("Threat Risk:", risk)

        if risk == "HIGH":
            action = "SIMULATE IP BLOCKING"

        elif risk == "MEDIUM":
            action = "INCREASE MONITORING"

        else:
            action = "ALLOW NORMAL ACTIVITY"

        print("Defensive Action:", action)

        return action


# Test the Defence Agent

agent = DefenceAgent()

agent.respond("192.168.1.10", "LOW")
agent.respond("192.168.1.20", "HIGH")
agent.respond("192.168.1.30", "MEDIUM")
