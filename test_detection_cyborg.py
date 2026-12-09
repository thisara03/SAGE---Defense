
from pprint import pprint

from CybORG.Simulator.HostEvents import NetworkConnection
from CybORG.Simulator.Actions import Sleep

from environment.cyborg_setup import create_cyborg_environment
from agents.detection_agent import DetectionAgent


def main():

    print("\n========== SAGE-DEFENCE DETECTION + CAGE4 TEST ==========")

    # 1. Initialize CAGE4
    cyborg = create_cyborg_environment()
    cyborg.reset(seed=42)

    state = cyborg.environment_controller.state
    agent = "blue_agent_0"

    # 2. Identify a monitored host
    session = state.sessions[agent][0]
    hostname = session.hostname
    host = state.hosts[hostname]

    print("\n[1] TARGET HOST")
    print(hostname)

    # 3. Inject a simulated network event
    event = NetworkConnection(
        local_address=state.hostname_ip_map[hostname],
        local_port=4444,
        remote_address=state.hostname_ip_map[
            "restricted_zone_a_subnet_user_host_0"
        ],
        remote_port=5555,
        pid=8086
    )

    host.events.network_connections.append(event)

    print("\n[2] SIMULATED NETWORK EVENT INJECTED")
    print("Local port: 4444")
    print("Remote port: 5555")
    print("PID: 8086")

    # 4. Execute CAGE4 simulation step
    result = cyborg.step(
        agent=agent,
        action=Sleep()
    )

    observation = result.observation

    print("\n[3] CAGE4 OBSERVATION RECEIVED")

    # 5. Run Detection Agent on raw observation
    detector = DetectionAgent()

    alerts = detector.analyse_observation(
        observation,
        agent_name=agent
    )

    print("\n[4] DETECTION RESULTS")
    pprint(alerts)

    # 6. Validate the result
    assert isinstance(alerts, list)

    assert len(alerts) >= 1, (
        "Expected a detection alert, but none was generated. "
        "Inspect the actual CAGE4 observation structure."
    )

    suspicious_port_alerts = [
        alert for alert in alerts
        if alert["event_type"] == "SUSPICIOUS_REMOTE_PORT"
    ]

    assert len(suspicious_port_alerts) >= 1, (
        "Expected a suspicious remote port alert."
    )

    detected = suspicious_port_alerts[0]

    assert detected["details"]["hostname"] == hostname
    assert detected["details"]["remote_port"] == 5555
    assert detected["details"]["pid"] == 8086

    print("\n[PASS] CAGE4 observation reached Detection Agent")
    print("[PASS] Suspicious remote port was detected")
    print("[PASS] Hostname, remote port and PID were extracted")

    print("\n========== INTEGRATION TEST PASSED ==========")


if __name__ == "__main__":
    main()
