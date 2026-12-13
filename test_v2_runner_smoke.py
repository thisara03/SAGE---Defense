"""Short collection-only smoke test against the local CAGE4 installation.

This test creates temporary in-memory models and an environment. It does not
call trainer.update(), train.py, or save/load any model checkpoint.
"""

import torch

from agents.sage_blue_agent import SAGEBlueAgent  # noqa: F401 - verifies project import path
from environment.cyborg_setup import create_cyborg_environment
from mappo.actor_network import ActorNetwork
from mappo.central_critic import CentralCritic
from mappo.environment_runner_v2 import CAGE4MAPPOEnvironmentRunnerV2
from mappo.trainer_v2 import MAPPOTrainerV2


def main():
    torch.manual_seed(42)

    agent_names = list(CAGE4MAPPOEnvironmentRunnerV2.AGENT_NAMES)
    actors = {
        agent: ActorNetwork(observation_size=16, action_size=8)
        for agent in agent_names
    }
    critic = CentralCritic(state_size=80)
    trainer = MAPPOTrainerV2(actors=actors, critic=critic)

    env = create_cyborg_environment(steps=8, seed=42)
    runner = CAGE4MAPPOEnvironmentRunnerV2(
        cyborg=env,
        actors=actors,
        trainer=trainer,
        max_steps=8,
        device="cpu",
    )

    metrics = runner.run_episode(seed=42, update_policy=False)

    assert metrics["episode_steps"] > 0
    assert metrics["environment_steps_recorded"] == metrics["episode_steps"]

    for agent in agent_names:
        stats = metrics["execution_statistics"][agent]
        assert stats["accepted"] == (
            stats["completed"] + stats["truncated_in_progress"]
        ), f"Decision accounting mismatch for {agent}: {stats}"

        for transition in runner.buffers[agent].get_batch():
            assert transition["accepted"] is True
            assert transition["duration"] >= 1
            assert transition["execution_status"] in {
                "EXECUTED",
                "IN_PROGRESS_AT_EPISODE_END",
            }

    print("V2 collection-only smoke test PASSED")
    print("Episode steps:", metrics["episode_steps"])
    print("Environment records:", metrics["environment_steps_recorded"])
    print("Decision counts:", metrics["decision_counts"])
    print("Execution statistics:", metrics["execution_statistics"])
    print("Training update performed:", metrics["training_metrics"] is not None)


if __name__ == "__main__":
    main()