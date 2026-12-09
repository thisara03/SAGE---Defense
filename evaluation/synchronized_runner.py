
import csv
from pathlib import Path

from CybORG.Simulator.Actions import Sleep

from environment.cyborg_setup import (
    create_cyborg_environment,
    get_blue_agent_names,
)

from agents.detection_agent import DetectionAgent
from evaluation.ground_truth_logger import GroundTruthLogger


def save_detection_alerts(alerts, filepath):
    """Save Detection Agent alerts separately from ground truth."""

    fields = [
        "simulation_step",
        "blue_agent",
        "event_type",
        "severity",
        "description",
        "hostname",
        "remote_ip",
        "remote_port",
        "local_port",
        "pid",
        "alert_timestamp",
    ]

    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        for item in alerts:
            details = item["details"]

            writer.writerow({
                "simulation_step": item["simulation_step"],
                "blue_agent": item["blue_agent"],
                "event_type": item["event_type"],
                "severity": item["severity"],
                "description": item["description"],
                "hostname": details.get("hostname"),
                "remote_ip": details.get("remote_ip"),
                "remote_port": details.get("remote_port"),
                "local_port": details.get("local_port"),
                "pid": details.get("pid"),
                "alert_timestamp": item["timestamp"],
            })

    return path


def main():

    max_steps = 30
    seed = 42

    print("\n========== SAGE-DEFENCE SYNCHRONIZED EVALUATION ==========")

    # 1. Create CAGE4
    env = create_cyborg_environment(
        steps=max_steps,
        seed=seed
    )

    env.reset(seed=seed)

    controller = env.environment_controller

    blue_agents = get_blue_agent_names()

    # 2. Separate detector for each Blue agent
    detectors = {
        agent: DetectionAgent()
        for agent in blue_agents
    }

    # 3. Ground-truth collector
    ground_truth = GroundTruthLogger()

    all_alerts = []

    print("\nStarting simulation...")
    print("Seed:", seed)
    print("Maximum steps:", max_steps)

    # 4. Execute simulation
    for step in range(1, max_steps + 1):

        observations, rewards, dones, infos = (
            env.parallel_step(
                actions={
                    agent: Sleep()
                    for agent in blue_agents
                }
            )
        )

        # RED STREAM: evaluation-only ground truth
        new_ground_truth = ground_truth.collect_step(
            controller,
            step
        )

        # BLUE STREAM: detection only
        step_alert_count = 0

        for agent in blue_agents:

            blue_observation = observations.get(agent)

            if blue_observation is None:
                continue

            alerts = detectors[agent].analyse_observation(
                blue_observation,
                agent_name=agent
            )

            for alert in alerts:

                record = {
                    **alert,
                    "simulation_step": step,
                    "blue_agent": agent,
                }

                all_alerts.append(record)
                step_alert_count += 1

        print(
            f"Step {step}: "
            f"Red records={len(new_ground_truth)}, "
            f"Blue alerts={step_alert_count}"
        )

        # Stop if CAGE4 has finished
        if controller.done:
            print("\nCAGE4 simulation completed.")
            break

    # 5. Export separate datasets
    output_dir = Path("evaluation/results")
    output_dir.mkdir(parents=True, exist_ok=True)

    ground_truth_path = ground_truth.save_csv(
        output_dir / f"seed_{seed}_ground_truth.csv"
    )

    alerts_path = save_detection_alerts(
        all_alerts,
        output_dir / f"seed_{seed}_detection_alerts.csv"
    )

    # 6. Summary
    print("\n========== EVALUATION SUMMARY ==========")

    print("Simulation steps:", step)
    print("Ground-truth:", ground_truth.summary())
    print("Total detection alerts:", len(all_alerts))

    print("\nAlert severity distribution:")

    for severity in ("HIGH", "MEDIUM", "LOW"):

        count = sum(
            alert["severity"] == severity
            for alert in all_alerts
        )

        print(f"{severity}: {count}")

    print("\nOUTPUT FILES:")
    print(ground_truth_path.resolve())
    print(alerts_path.resolve())

    print("\n========== EVALUATION COMPLETED ==========")


if __name__ == "__main__":
    main()
