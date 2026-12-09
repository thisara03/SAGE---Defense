
import torch

from environment.cyborg_setup import create_cyborg_environment
from mappo.actor_network import ActorNetwork
from mappo.central_critic import CentralCritic
from mappo.trainer import MAPPOTrainer
from mappo.environment_runner import CAGE4MAPPOEnvironmentRunner


OBSERVATION_SIZE = 16
NUMBER_OF_AGENTS = 5
ACTION_SIZE = 8
GLOBAL_STATE_SIZE = 80

ENVIRONMENT_STEPS = 5
RUNNER_MAX_STEPS = 1
SEED = 42


class RecordingTrainer:

    def __init__(self, trainer):
        self.trainer = trainer
        self.received_next_state = None

    def update(self, buffers, next_global_state=None):
        self.received_next_state = next_global_state

        return self.trainer.update(
            buffers,
            next_global_state=next_global_state
        )


def main():

    print("\n===================================")
    print(" SAGE-DEFENCE TRUNCATION TEST")
    print("===================================\n")

    actors = {
        f"blue_agent_{i}": ActorNetwork(
            observation_size=OBSERVATION_SIZE,
            action_size=ACTION_SIZE
        )
        for i in range(NUMBER_OF_AGENTS)
    }

    critic = CentralCritic(
        state_size=GLOBAL_STATE_SIZE
    )

    base_trainer = MAPPOTrainer(
        actors=actors,
        critic=critic,
        epochs=2,
        device="cpu"
    )

    recording_trainer = RecordingTrainer(base_trainer)

    cyborg = create_cyborg_environment(
        steps=ENVIRONMENT_STEPS,
        seed=SEED
    )

    runner = CAGE4MAPPOEnvironmentRunner(
        cyborg=cyborg,
        actors=actors,
        trainer=recording_trainer,
        max_steps=RUNNER_MAX_STEPS,
        device="cpu"
    )

    result = runner.run_episode(seed=SEED)

    print("Episode steps:", result["episode_steps"])
    print("Episode terminated:", result["episode_done"])
    print("Episode truncated:", result["truncated"])

    assert result["episode_steps"] == RUNNER_MAX_STEPS
    assert result["episode_done"] is False
    assert result["truncated"] is True

    print("\n[PASS] Episode was time-limit truncated")

    final_state = recording_trainer.received_next_state

    assert final_state is not None

    print("[PASS] Final global state was passed to trainer")
    print("Final state shape:", tuple(final_state.shape))

    assert final_state.shape == (GLOBAL_STATE_SIZE,)

    print("[PASS] Final global state has the expected 80 features")

    print("\n===================================")
    print(" TRUNCATION TEST PASSED")
    print("===================================")


if __name__ == "__main__":
    main()

