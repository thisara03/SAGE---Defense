"""Audit decision durations and reward aggregation in a CAGE4 episode.

Collection only: no optimizer update and no checkpoint writes.
"""

import math
import torch

from environment.cyborg_setup import create_cyborg_environment
from mappo.actor_network import ActorNetwork
from mappo.central_critic import CentralCritic
from mappo.environment_runner_v2 import CAGE4MAPPOEnvironmentRunnerV2
from mappo.trainer_v2 import MAPPOTrainerV2


def main():
    torch.manual_seed(42)
    agents = list(CAGE4MAPPOEnvironmentRunnerV2.AGENT_NAMES)
    gamma = 0.99

    actors = {
        agent: ActorNetwork(16, 8)
        for agent in agents
    }
    critic = CentralCritic(80)
    trainer = MAPPOTrainerV2(actors=actors, critic=critic, gamma=gamma, epochs=1)
    env = create_cyborg_environment(steps=10, seed=43)
    runner = CAGE4MAPPOEnvironmentRunnerV2(
        cyborg=env,
        actors=actors,
        trainer=trainer,
        max_steps=10,
        device="cpu",
    )

    metrics = runner.run_episode(
        seed=43,
        update_policy=False,
        deterministic=False,
    )
    environment_steps = runner.environment_buffer.steps
    total_transitions = 0

    for agent in agents:
        transitions = runner.buffers[agent].get_batch()
        previous_end = -1
        print(f"{agent}: {len(transitions)} decisions")

        for transition in transitions:
            start = transition["start_step"]
            end = transition["end_step"]
            duration = transition["duration"]
            assert start <= end
            assert duration == end - start + 1
            assert start > previous_end, f"Overlapping decisions for {agent}"
            previous_end = end

            relevant = environment_steps[start:end + 1]
            assert len(relevant) == duration

            undiscounted = sum(item["reward"] for item in relevant)
            assert math.isclose(
                undiscounted,
                transition["undiscounted_reward"],
                rel_tol=1e-5,
                abs_tol=1e-5,
            )

            discounted = sum(
                (gamma ** offset) * item["reward"]
                for offset, item in enumerate(relevant)
            )
            assert math.isclose(
                discounted,
                transition["reward"],
                rel_tol=1e-5,
                abs_tol=1e-5,
            )

            assert transition["accepted"] is True
            if transition["execution_status"] == "EXECUTED":
                assert transition["executed"] is True
            else:
                assert transition["execution_status"] == "IN_PROGRESS_AT_EPISODE_END"
                assert transition["executed"] is False

            total_transitions += 1

    assert len(environment_steps) == metrics["episode_steps"]
    print("Transition audit PASSED")
    print("Environment steps:", metrics["episode_steps"])
    print("Decision transitions:", total_transitions)
    print("No optimizer update or checkpoint save performed.")


if __name__ == "__main__":
    main()
