
import csv
from pathlib import Path

from CybORG.Simulator.Actions import Sleep

from environment.cyborg_setup import (
    create_cyborg_environment,
    get_blue_agent_names,
)

from agents.detection_agent import DetectionAgent
from evaluation.ground_truth_logger import GroundTruthLogger
from evaluation.synchronized_runner import save_detection_alerts
from evaluation.event_correlator import EventCorrelator
from evaluation.alert_correlator import AlertCorrelator


# --------------------------------------------------
# EXPERIMENT CONFIGURATION
# --------------------------------------------------

MAX_STEPS = 30

SEEDS = [42, 100, 101, 102, 103, 104]

# New directory: previous experiment results remain untouched.
OUTPUT_DIR = Path(
    "evaluation/results/source_target_v5_incident_correlation"
)


# --------------------------------------------------
# RUN ONE EXPERIMENT
# --------------------------------------------------

def run_seed(seed):

    print("\n" + "=" * 60)
    print(f"STARTING EXPERIMENT: SEED {seed}")
    print("=" * 60)

    env = create_cyborg_environment(
        steps=MAX_STEPS,
        seed=seed
    )

    env.reset(seed=seed)

    controller = env.environment_controller

    blue_agents = get_blue_agent_names()

    detectors = {
        agent: DetectionAgent()
        for agent in blue_agents
    }

    ground_truth = GroundTruthLogger()

    all_alerts = []

    completed_steps = 0

    # --------------------------------------------------
    # 1. CAGE4 SIMULATION
    # --------------------------------------------------

    for step in range(1, MAX_STEPS + 1):

        observations, rewards, dones, infos = (
            env.parallel_step(
                actions={
                    agent: Sleep()
                    for agent in blue_agents
                }
            )
        )

        # Collect Red-agent ground truth.
        new_ground_truth = ground_truth.collect_step(
            controller,
            step
        )

        step_alert_count = 0

        # Collect Blue-agent detection alerts.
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

        completed_steps = step

        print(
            f"Seed {seed} | Step {step} | "
            f"Red records: {len(new_ground_truth)} | "
            f"Blue alerts: {step_alert_count}"
        )

        if controller.done:

            print(
                f"Seed {seed}: CAGE4 completed."
            )

            break

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------
    # 2. SAVE ORIGINAL DATASETS
    # --------------------------------------------------

    ground_truth_path = ground_truth.save_csv(
        OUTPUT_DIR / f"seed_{seed}_ground_truth.csv"
    )

    alerts_path = save_detection_alerts(
        all_alerts,
        OUTPUT_DIR / f"seed_{seed}_detection_alerts.csv"
    )

    # --------------------------------------------------
    # 3. BLUE ALERT CORRELATION
    # --------------------------------------------------

    print("\nCorrelating Blue detection alerts...")

    alert_correlator = AlertCorrelator()

    incidents = alert_correlator.correlate(
        all_alerts
    )

    incidents_path = (
        OUTPUT_DIR / f"seed_{seed}_incidents.csv"
    )

    incident_summary = alert_correlator.summary()

    if incidents:

        alert_correlator.save_csv(
            incidents_path
        )

    else:

        # Create an empty CSV with the expected schema.
        incidents_path.write_text(
            "incident_id,simulation_step,blue_agent,"
            "hostname,remote_ip,remote_ports,local_ports,"
            "incident_severity,alert_count,indicator_count,"
            "event_types,original_severities,"
            "correlation_reason,original_alerts,"
            "attack_confirmed\n",
            encoding="utf-8"
        )

    # --------------------------------------------------
    # 4. RED GROUND-TRUTH CORRELATION
    # --------------------------------------------------

    print("\nCorrelating alerts against Red ground truth...")

    ground_truth_correlator = EventCorrelator(
        seed=seed
    )

    ground_truth_correlator.load_datasets(
        ground_truth_path,
        alerts_path
    )

    ground_truth_correlator.correlate()

    correlation_path = (
        ground_truth_correlator.save_report(
            OUTPUT_DIR / f"seed_{seed}_correlation.csv"
        )
    )

    correlation_summary = (
        ground_truth_correlator.summary()
    )

    # --------------------------------------------------
    # 5. COMBINED SEED SUMMARY
    # --------------------------------------------------

    result = {

        "seed": seed,

        "simulation_steps": completed_steps,

        "ground_truth_records": len(
            ground_truth.records
        ),

        "detection_alerts": len(
            all_alerts
        ),

        "consolidated_incidents":
            incident_summary[
                "total_incidents"
            ],

        "multi_alert_incidents":
            incident_summary[
                "multi_alert_incidents"
            ],

        "incident_severity_distribution":
            str(
                incident_summary[
                    "severity_distribution"
                ]
            ),

        "strong_source_target_matches":
            correlation_summary[
                "strong_source_target_matches"
            ],

        "partial_host_matches":
            correlation_summary[
                "partial_host_matches"
            ],

        "partial_source_matches":
            correlation_summary[
                "partial_source_matches"
            ],

        "same_step_subnet_associations":
            correlation_summary[
                "same_step_subnet_associations"
            ],

        "unmatched_alerts":
            correlation_summary[
                "unmatched_alerts"
            ],

        "confirmed_attack_detections":
            correlation_summary[
                "confirmed_attack_detections"
            ],

        "attack_detection_status":
            correlation_summary[
                "attack_detection_status"
            ],
    }

    # --------------------------------------------------
    # 6. DISPLAY SEED RESULTS
    # --------------------------------------------------

    print("\nSEED SUMMARY")

    for key, value in result.items():

        print(
            f"{key}: {value}"
        )

    print("\nGENERATED FILES")

    print(ground_truth_path)
    print(alerts_path)
    print(incidents_path)
    print(correlation_path)

    return result


# --------------------------------------------------
# SAVE AGGREGATE RESULTS
# --------------------------------------------------

def save_aggregate_summary(results):

    if not results:

        raise ValueError(
            "No experiment results to save."
        )

    output_path = (
        OUTPUT_DIR / "multi_seed_summary.csv"
    )

    fields = list(
        results[0].keys()
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        writer.writerows(results)

    return output_path


# --------------------------------------------------
# MAIN EXPERIMENT
# --------------------------------------------------

def main():

    print("\n" + "=" * 60)

    print(
        "SAGE-DEFENCE MULTI-SEED INCIDENT CORRELATION"
    )

    print("=" * 60)

    print("Seeds:", SEEDS)

    print(
        "Maximum steps per seed:",
        MAX_STEPS
    )

    print(
        "Output directory:",
        OUTPUT_DIR
    )

    results = []

    # Execute all experimental seeds.
    for seed in SEEDS:

        try:

            result = run_seed(seed)

            results.append(result)

        except Exception as error:

            print("\nEXPERIMENT FAILED")

            print(
                "Seed:",
                seed
            )

            print(
                "Error:",
                repr(error)
            )

            raise

    # Save aggregate report.
    summary_path = save_aggregate_summary(
        results
    )

    # --------------------------------------------------
    # FINAL AGGREGATED REPORT
    # --------------------------------------------------

    print("\n" + "=" * 60)

    print(
        "MULTI-SEED EVALUATION COMPLETED"
    )

    print("=" * 60)

    print("\nAGGREGATED RESULTS")

    for result in results:

        print(
            f"Seed {result['seed']} | "
            f"GT: {result['ground_truth_records']} | "
            f"Alerts: {result['detection_alerts']} | "
            f"Incidents: {result['consolidated_incidents']} | "
            f"Multi-alert: {result['multi_alert_incidents']} | "
            f"Strong matches: "
            f"{result['strong_source_target_matches']}"
        )

    print("\nAggregate report:")

    print(
        summary_path.resolve()
    )

    print(
        "\nIMPORTANT: Incident grouping does not establish "
        "attack confirmation. Ground-truth associations "
        "are reported separately."
    )

    print(
        "\nNOTE: This experiment uses Sleep actions for all "
        "Blue agents. It evaluates detection and correlation, "
        "not trained MAPPO defensive performance."
    )


if __name__ == "__main__":

    main()
