
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

from mappo.actor_network import ActorNetwork
from mappo.central_critic import CentralCritic
from mappo.trainer import MAPPOTrainer
from mappo.policy_evaluator import PolicyEvaluator


# ==========================================
# EVALUATION CONFIGURATION
# ==========================================

CHECKPOINT_PATH = Path("sage_defence_checkpoint.pth")
CSV_PATH = Path("evaluation_results.csv")

DEVICE = "cpu"

OBSERVATION_SIZE = 16
GLOBAL_STATE_SIZE = 80
ACTION_SIZE = 8

MAX_STEPS = 100

EVALUATION_SEEDS = [100, 101, 102, 103, 104]

AGENT_NAMES = [
    "blue_agent_0",
    "blue_agent_1",
    "blue_agent_2",
    "blue_agent_3",
    "blue_agent_4",
]


# ==========================================
# MAIN EVALUATION FUNCTION
# ==========================================

def main():

    print("=" * 60)
    print("SAGE-DEFENCE POLICY EVALUATION")
    print("=" * 60)

    # --------------------------------------
    # Reproducibility
    # --------------------------------------

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    # --------------------------------------
    # Check checkpoint
    # --------------------------------------

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    print("\nLoading trained checkpoint...")

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    checkpoint_episode = checkpoint.get("episode")

    print(f"Checkpoint episode: {checkpoint_episode}")

    if checkpoint_episode != 20:
        raise ValueError(
            "Expected the episode 20 checkpoint. "
            f"Found episode {checkpoint_episode}."
        )

    # --------------------------------------
    # Initialize actor networks
    # --------------------------------------

    actors = {
        name: ActorNetwork(
            OBSERVATION_SIZE,
            ACTION_SIZE
        ).to(DEVICE)
        for name in AGENT_NAMES
    }

    # --------------------------------------
    # Initialize central critic
    # --------------------------------------

    critic = CentralCritic(
        GLOBAL_STATE_SIZE
    ).to(DEVICE)

    # --------------------------------------
    # Restore trained parameters
    # --------------------------------------

    if set(checkpoint["actors"]) != set(AGENT_NAMES):
        raise ValueError(
            "Checkpoint actor names do not match expected agents."
        )

    for name in AGENT_NAMES:
        actors[name].load_state_dict(
            checkpoint["actors"][name]
        )

    critic.load_state_dict(
        checkpoint["critic"]
    )

    print("Five actor networks restored successfully.")
    print("Central critic restored successfully.")

    # --------------------------------------
    # Initialize MAPPO trainer
    # --------------------------------------

    trainer = MAPPOTrainer(
        actors=actors,
        critic=critic
    )

    # --------------------------------------
    # Initialize policy evaluator
    # --------------------------------------

    evaluator = PolicyEvaluator(
        actors=actors,
        trainer=trainer,
        max_steps=MAX_STEPS,
        device=DEVICE
    )

    # --------------------------------------
    # Run independent evaluations
    # --------------------------------------

    print("\nEvaluation seeds:", EVALUATION_SEEDS)
    print("Training updates: DISABLED")
    print("Action selection: DETERMINISTIC")

    results = evaluator.evaluate(
        seeds=EVALUATION_SEEDS
    )

    statistics = results["statistics"]
    episodes = results["episodes"]

    # --------------------------------------
    # Export episode results to CSV
    # --------------------------------------

    fieldnames = [
        "evaluation_seed",
        "episode_reward",
        "episode_steps",
        "episode_done",
        "truncated",
        "average_team_reward_per_step",
        "action_counts"
    ]

    with open(
        CSV_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for episode in episodes:

            writer.writerow({
                "evaluation_seed": episode["evaluation_seed"],
                "episode_reward": episode["episode_reward"],
                "episode_steps": episode["episode_steps"],
                "episode_done": episode["episode_done"],
                "truncated": episode["truncated"],
                "average_team_reward_per_step":
                    episode["average_team_reward_per_step"],
                "action_counts": json.dumps(
                    episode["action_counts"]
                )
            })

    # --------------------------------------
    # Display evaluation statistics
    # --------------------------------------

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    print(
        f"Number of episodes: "
        f"{statistics['number_of_episodes']}"
    )

    print(
        f"Evaluation seeds: "
        f"{statistics['evaluation_seeds']}"
    )

    print(
        f"Mean episode reward: "
        f"{statistics['mean_episode_reward']:.4f}"
    )

    print(
        f"Standard deviation of reward: "
        f"{statistics['std_episode_reward']:.4f}"
    )

    print(
        f"Mean reward per step: "
        f"{statistics['mean_reward_per_step']:.4f}"
    )

    print(
        f"Mean episode length: "
        f"{statistics['mean_episode_length']:.2f}"
    )

    print(
        f"Termination rate: "
        f"{statistics['termination_rate']:.2%}"
    )

    print(
        f"Truncation rate: "
        f"{statistics['truncation_rate']:.2%}"
    )

    print("\nAction totals:")

    for action, count in statistics["action_totals"].items():
        print(f"  {action}: {count}")

    print("\nModel parameters unchanged:",
          statistics["model_parameters_unchanged"])

    print("\nCSV exported:", CSV_PATH.resolve())

    print("\nEvaluation completed successfully.")
    print("=" * 60)


# ==========================================
# EXECUTION ENTRY POINT
# ==========================================

if __name__ == "__main__":
    main()
