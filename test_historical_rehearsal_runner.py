
import numpy as np
import torch

from mappo.actor_network import ActorNetwork
from mappo.central_critic import CentralCritic
from mappo.trainer import MAPPOTrainer
from mappo.environment_runner import CAGE4MAPPOEnvironmentRunner
from continual_learning.continual_learning_manager import (
    ContinualLearningManager
)


def main():

    print("\n=== SAGE-DEFENCE HISTORICAL REHEARSAL TEST ===")

    # 1. Create five independent MAPPO actors
    agent_names = [
        "blue_agent_0",
        "blue_agent_1",
        "blue_agent_2",
        "blue_agent_3",
        "blue_agent_4"
    ]

    actors = {
        name: ActorNetwork(
            observation_size=16,
            action_size=8
        )
        for name in agent_names
    }

    # 2. Create central critic and trainer
    critic = CentralCritic(state_size=80)

    trainer = MAPPOTrainer(
        actors=actors,
        critic=critic,
        epochs=2
    )

    # 3. Create continual learning manager
    manager = ContinualLearningManager(
        replay_capacity=100,
        historical_ratio=0.5,
        seed=42
    )

    # 4. Add two historical experiences per agent
    action_mask = np.array(
        [True, True, False, False, False, False, False, False],
        dtype=bool
    )

    for agent_name in agent_names:

        for sample_number in range(2):

            experience = {
                "agent_name": agent_name,
                "observation": np.random.rand(16).astype(np.float32),
                "global_state": np.random.rand(80).astype(np.float32),
                "action": sample_number,
                "action_mask": action_mask.copy(),
                "log_prob": -0.5,
                "action_probs": np.array(
                    [0.5, 0.5, 0, 0, 0, 0, 0, 0],
                    dtype=np.float32
                ),
                "reward": 0.0,
                "next_observation": np.random.rand(16).astype(np.float32),
                "next_global_state": np.random.rand(80).astype(np.float32),
                "done": False
            }

            manager.add_experience(experience)

    print("Added 10 experiences.")

    # 5. Consolidate recent experiences into historical memory
    consolidated = manager.consolidate_experiences()

    print("Consolidated experiences:", consolidated)

    # 6. Create runner without starting CAGE4
    runner = CAGE4MAPPOEnvironmentRunner(
        cyborg=None,
        actors=actors,
        trainer=trainer,
        continual_learning_manager=manager
    )

    # 7. Execute historical rehearsal
    results = runner.run_historical_rehearsal(
        batch_size=2,
        rehearsal_coef=0.01
    )

    print("\n=== REHEARSAL RESULTS ===")

    for agent_name, result in results["rehearsal_results"].items():
        print(f"\n{agent_name}:")
        print(result)

    print("\nAgents rehearsed:", results["agents_rehearsed"])
    print("Total samples used:", results["total_samples_used"])

    # 8. Verify expected results
    assert results["agents_rehearsed"] == 5, (
        "Expected all five agents to rehearse."
    )

    assert results["total_samples_used"] == 10, (
        "Expected 10 historical samples."
    )

    for agent_name in agent_names:
        assert (
            results["rehearsal_results"][agent_name]["status"]
            == "COMPLETED"
        )

    print("\nPASS: All five agents completed historical rehearsal.")
    print("PASS: Ten historical experiences were used.")
    print("PASS: No CAGE4 episode was started.")


if __name__ == "__main__":
    main()
