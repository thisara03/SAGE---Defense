
import csv
import random
from pathlib import Path

import numpy as np
import torch

from mappo.actor_network import ActorNetwork
from mappo.central_critic import CentralCritic
from mappo.trainer import MAPPOTrainer
from mappo.environment_runner import CAGE4MAPPOEnvironmentRunner

from environment.cyborg_setup import create_cyborg_environment

from continual_learning.continual_learning_manager import (
    ContinualLearningManager
)
from continual_learning.drift_detector import ConceptDriftDetector


# ==========================================
# TRAINING CONFIGURATION
# ==========================================

EPISODES = 20
MAX_STEPS = 100
SEED = 42
DEVICE = "cpu"

OBSERVATION_SIZE = 16
GLOBAL_STATE_SIZE = 80
ACTION_SIZE = 8

AGENT_NAMES = [
    "blue_agent_0",
    "blue_agent_1",
    "blue_agent_2",
    "blue_agent_3",
    "blue_agent_4",
]

CHECKPOINT_PATH = Path("sage_defence_checkpoint.pth")
CSV_PATH = Path("training_results.csv")


# ==========================================
# MAIN TRAINING FUNCTION
# ==========================================

def main():

    # Reproducibility
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    # --------------------------------------
    # Initialise MAPPO actors
    # --------------------------------------

    actors = {
        name: ActorNetwork(
            OBSERVATION_SIZE,
            ACTION_SIZE
        ).to(DEVICE)
        for name in AGENT_NAMES
    }

    # --------------------------------------
    # Initialise central critic
    # --------------------------------------

    critic = CentralCritic(
        GLOBAL_STATE_SIZE
    ).to(DEVICE)

    # --------------------------------------
    # Initialise MAPPO trainer
    # --------------------------------------

    trainer = MAPPOTrainer(
        actors=actors,
        critic=critic
    )

    # --------------------------------------
    # Continual learning manager
    # --------------------------------------

    continual_manager = ContinualLearningManager(
        replay_capacity=1000,
        historical_ratio=0.5,
        seed=SEED
    )

    # --------------------------------------
    # ADWIN drift detector
    # --------------------------------------

    drift_detector = ConceptDriftDetector(
        delta=0.002
    )

    # --------------------------------------
    # Create CAGE4 environment
    # --------------------------------------

    environment = create_cyborg_environment(
        steps=MAX_STEPS,
        seed=SEED
    )

    # --------------------------------------
    # Initialise environment runner
    # --------------------------------------

    runner = CAGE4MAPPOEnvironmentRunner(
        cyborg=environment,
        actors=actors,
        trainer=trainer,
        max_steps=MAX_STEPS,
        device=DEVICE,
        continual_learning_manager=continual_manager,
        drift_detector=drift_detector
    )

    # --------------------------------------
    # CSV training log
    # --------------------------------------

    with open(
        CSV_PATH,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        csv_writer = csv.writer(csv_file)

        csv_writer.writerow([
            "episode",
            "reward",
            "steps",
            "episode_done",
            "truncated",
            "drift_detected",
            "adaptation_triggered",
            "critic_loss",
            "entropy"
        ])

        print("SAGE-Defence MAPPO training started")
        print(f"Total episodes: {EPISODES}")
        print("-" * 55)

        # ==================================
        # TRAINING LOOP
        # ==================================

        for episode in range(1, EPISODES + 1):

            result = runner.run_episode(
                seed=SEED + episode
            )

            drift = result.get("drift_detection") or {}
            adaptation = result.get("adaptation") or {}
            metrics = result.get("training_metrics") or {}

            drift_detected = drift.get(
                "drift_detected", False
            )

            adaptation_triggered = adaptation.get(
                "adaptation_triggered", False
            )

            critic_loss = metrics.get(
                "critic_loss", ""
            )

            entropy = metrics.get(
                "entropy", ""
            )

            # ----------------------------------
            # Display episode results
            # ----------------------------------

            print(
                f"Episode {episode}/{EPISODES} | "
                f"Reward: {result['episode_reward']:.2f} | "
                f"Steps: {result['episode_steps']} | "
                f"Drift: {drift_detected} | "
                f"Adaptation: {adaptation_triggered}"
            )

            # ----------------------------------
            # Save CSV record
            # ----------------------------------

            csv_writer.writerow([
                episode,
                result["episode_reward"],
                result["episode_steps"],
                result["episode_done"],
                result["truncated"],
                drift_detected,
                adaptation_triggered,
                critic_loss,
                entropy
            ])

            csv_file.flush()

            # ----------------------------------
            # Save model checkpoint
            # ----------------------------------

            torch.save(
                {
                    "episode": episode,
                    "actors": {
                        name: actor.state_dict()
                        for name, actor in actors.items()
                    },
                    "critic": critic.state_dict(),
                    "trainer_metrics": metrics,
                    "seed": SEED
                },
                CHECKPOINT_PATH
            )

    # ======================================
    # TRAINING COMPLETED
    # ======================================

    print("-" * 55)
    print("Training completed successfully.")
    print(f"CSV results: {CSV_PATH}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
