
from collections import defaultdict
from pprint import pprint

from CybORG.Simulator.Actions import Sleep

from environment.cyborg_setup import (
    create_cyborg_environment,
    get_blue_agent_names,
)
from agents.detection_agent import DetectionAgent


def main():

    print("\n========== NATURAL RED ACTIVITY EXPERIMENT ==========")

    seed = 42
    max_steps = 30

    # 1. Initialize the normal SAGE-Defence CAGE4 environment
    cyborg = create_cyborg_environment(steps=max_steps, seed=seed)
    cyborg.reset(seed=seed)

    blue_agents = get_blue_agent_names()

    detector = DetectionAgent()

    # 2. Initialize experiment statistics
    statistics = {
        agent: {
            "steps_observed": 0,
            "steps_with_connections": 0,
            "connection_records": 0,
            "alerts": 0,
        }
        for agent in blue_agents
    }

    alert_history = defaultdict(list)

    print("\n[1] ENVIRONMENT INITIALIZED")
    print("Seed:", seed)
    print("Maximum steps:", max_steps)
    print("Blue agents:", blue_agents)
    print("Red and Green agents use their configured CAGE4 behaviour.")

    # 3. Execute simulation
    for step in range(max_steps):

        # Supply only Blue actions.
        # CAGE4 selects actions for the other active agents.
        blue_actions = {
            agent: Sleep()
            for agent in blue_agents
        }

        observations, rewards, dones, infos = (
            cyborg.parallel_step(actions=blue_actions)
        )

        print(f"\n--- Simulation Step {step + 1} ---")

        # 4. Inspect each Blue agent's own observation
        for agent in blue_agents:

            observation = observations.get(agent)

            if observation is None:
                continue

            statistics[agent]["steps_observed"] += 1

            data = getattr(observation, "data", observation)

            connection_count = 0

            if isinstance(data, dict):

                for hostname, host_data in data.items():

                    if not isinstance(host_data, dict):
                        continue

                    processes = host_data.get("Processes", [])

                    if not isinstance(processes, list):
                        continue

                    for process in processes:

                        if not isinstance(process, dict):
                            continue

                        connections = process.get("Connections", [])

                        if isinstance(connections, list):
                            connection_count += len(connections)

            if connection_count > 0:
                statistics[agent]["steps_with_connections"] += 1
                statistics[agent]["connection_records"] += connection_count

            # 5. Run Detection Agent on the actual observation
            alerts = detector.analyse_observation(
                observation,
                agent_name=agent,
            )

            statistics[agent]["alerts"] += len(alerts)

            for alert in alerts:
                alert_history[agent].append({
                    "step": step + 1,
                    "event_type": alert.get("event_type"),
                    "severity": alert.get("severity"),
                    "details": alert.get("details", {}),
                })

            print(
                f"{agent}: "
                f"connections={connection_count}, "
                f"alerts={len(alerts)}"
            )

        if any(dones.values()):
            print("\nSimulation termination reported.")
            break

    # 6. Print experiment results
    print("\n========== EXPERIMENT RESULTS ==========")

    for agent in blue_agents:

        result = statistics[agent]

        print(f"\nAgent: {agent}")
        print("Observation steps:", result["steps_observed"])
        print("Steps containing connections:", result["steps_with_connections"])
        print("Connection records:", result["connection_records"])
        print("Detection alerts:", result["alerts"])

        print("Alert details:")
        pprint(alert_history[agent])

    # 7. Overall summary
    total_connections = sum(
        item["connection_records"]
        for item in statistics.values()
    )

    total_alerts = sum(
        item["alerts"]
        for item in statistics.values()
    )

    print("\n========== OVERALL SUMMARY ==========")
    print("Total observed connection records:", total_connections)
    print("Total detection alerts:", total_alerts)

    if total_connections == 0:
        print(
            "\nNOTE: No connection records were found in the "
            "observations collected during this run."
        )
        print(
            "This does not prove that Red performed no network activity."
        )

    if total_alerts == 0:
        print(
            "\nNOTE: The Detection Agent generated no alerts "
            "during this experiment."
        )

    print("\n========== EXPERIMENT COMPLETED ==========")


if __name__ == "__main__":
    main()
