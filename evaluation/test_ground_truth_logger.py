
from environment.cyborg_setup import create_cyborg_environment
from CybORG.Simulator.Actions import Sleep

from evaluation.ground_truth_logger import GroundTruthLogger


def main():
    env = create_cyborg_environment(steps=30, seed=42)
    env.reset(seed=42)

    controller = env.environment_controller
    logger = GroundTruthLogger()

    blue_agents = [
        f"blue_agent_{i}" for i in range(5)
    ]

    for step in range(30):
        env.parallel_step(
            actions={
                agent: Sleep()
                for agent in blue_agents
            }
        )

        new_records = logger.collect_step(
            controller,
            step + 1
        )

        print(
            f"Step {step + 1}: "
            f"{len(new_records)} completed Red actions"
        )

    print("\nGROUND-TRUTH SUMMARY")
    print(logger.summary())

    print("\nFIRST FIVE RECORDS")

    for record in logger.records[:5]:
        print(record)

    output_path = logger.save_csv()

    print("\nCSV SAVED:", output_path.resolve())


if __name__ == "__main__":
    main()
