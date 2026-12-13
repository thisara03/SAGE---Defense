"""One-episode, in-memory DA-DS-MAPPO optimizer smoke test.

Uses temporary models and a temporary CybORG environment. It does not load,
overwrite, or save any checkpoint.
"""

import copy
import math
import torch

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
    actor_before = {
        name: copy.deepcopy(actor.state_dict())
        for name, actor in actors.items()
    }
    critic_before = copy.deepcopy(critic.state_dict())

    trainer = MAPPOTrainerV2(
        actors=actors,
        critic=critic,
        gamma=0.99,
        gae_lambda=0.95,
        epochs=1,
    )
    env = create_cyborg_environment(steps=8, seed=42)
    runner = CAGE4MAPPOEnvironmentRunnerV2(
        cyborg=env,
        actors=actors,
        trainer=trainer,
        max_steps=8,
        device="cpu",
    )

    metrics = runner.run_episode(
        seed=42,
        update_policy=True,
        deterministic=False,
    )
    training = metrics["training_metrics"]
    assert training is not None, "Training update was not performed"

    for agent in agent_names:
        assert metrics["decision_counts"][agent] > 0
        assert math.isfinite(training["actor_losses"][agent])
        assert math.isfinite(training["entropy"][agent])

    assert math.isfinite(training["critic_loss"])
    assert training["critic_environment_records"] == metrics["episode_steps"]
    assert training["critic_optimizer_updates"] == trainer.epochs
    assert training["critic_steps"] == metrics["episode_steps"]  # compatibility

    for model in [*actors.values(), critic]:
        for parameter in model.parameters():
            assert torch.isfinite(parameter).all()

    for name, actor in actors.items():
        changed = any(
            not torch.equal(old, new.detach())
            for old, new in zip(actor_before[name].values(), actor.parameters())
        )
        assert changed, f"{name} parameters did not change"

    critic_changed = any(
        not torch.equal(old, new.detach())
        for old, new in zip(critic_before.values(), critic.parameters())
    )
    assert critic_changed, "Critic parameters did not change"

    print("DA-DS-MAPPO V2 optimizer smoke test PASSED")
    print("Environment steps:", metrics["episode_steps"])
    print("Critic environment records:", training["critic_environment_records"])
    print("Critic optimizer updates:", training["critic_optimizer_updates"])
    print("Actor updates:", len(training["actor_losses"]))
    print("No checkpoint was saved; updates were in memory only.")


if __name__ == "__main__":
    main()
