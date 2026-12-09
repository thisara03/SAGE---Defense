
from pprint import pprint
import numpy as np

from CybORG.Simulator.HostEvents import NetworkConnection
from CybORG.Simulator.Actions import Sleep

from environment.cyborg_setup import create_cyborg_environment
from environment.observation_adapter import ObservationAdapter


def main():

    print("\n========== SAGE-DEFENCE LIVE SECURITY EVENT TEST ==========")

    # 1. Create and reset CAGE4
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

    # 3. Inject a simulated network connection event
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

    print("\n[2] NETWORK EVENT INJECTED")
    print("Local port: 4444")
    print("Remote port: 5555")
    print("PID: 8086")

    # 4. Execute a simulation step.
    # CAGE4 monitoring collects host events during the step.
    result = cyborg.step(
        agent=agent,
        action=Sleep()
    )

    print("\n[3] BLUE AGENT OBSERVATION")
    pprint(result.observation)

    # 5. Extract the observation
    adapter = ObservationAdapter()

    features = adapter.extract_features(result.observation)

    print("\n[4] SAGE-DEFENCE FEATURE EXTRACTION")

    for name, value in zip(adapter.feature_names, features):
        print(f"{name:40s}: {value:.4f}")

    print("\nFeature vector:", features)
    print("Vector shape:", features.shape)
    print("Data type:", features.dtype)

    # 6. Validate feature vector
    assert features.shape == (16,), (
        f"Expected 16 features, received {features.shape}"
    )

    assert features.dtype == np.float32

    # 7. Validate network connection detection
    feature_indices = {
        name: index
        for index, name in enumerate(adapter.feature_names)
    }

    connection_count = features[
        feature_indices["connection_event_count"]
    ]

    process_connection_count = features[
        feature_indices["process_records_with_connections"]
    ]

    assert connection_count > 0, (
        "No network connection records detected in the observation"
    )

    assert process_connection_count > 0, (
        "No process records containing connections were detected"
    )

    print("\n[PASS] Live CAGE4 network event reached the observation")
    print("[PASS] ObservationAdapter extracted connection features")
    print("[PASS] Feature vector has 16 float32 values")

    # 8. Check whether events were consumed
    print("\n[5] REMAINING HOST EVENTS")
    print(
        "Network events:",
        len(host.events.network_connections)
    )

    print("\n========== END-TO-END TEST PASSED ==========")


if __name__ == "__main__":
    main()
