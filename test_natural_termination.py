
from test_truncation import (
    OBSERVATION_SIZE,
    NUMBER_OF_AGENTS,
    ACTION_SIZE,
    GLOBAL_STATE_SIZE,
    SEED,
    RecordingTrainer
)

from environment.cyborg_setup import create_cyborg_environment
from mappo.actor_network import ActorNetwork
from mappo.central_critic import CentralCritic
from mappo.trainer import MAPPOTrainer
from mappo.environment_runner import CAGE4MAPPOEnvironmentRunner


def main():

    print("\n===================================")
    print(" SAGE-DEFENCE NATURAL TERMINATION TEST")
    print("===================================\n")

    actors = {
        f"blue_agent_{i}": ActorNetwork(
            observation_size=OBSERVATION_SIZE,
            action_size=ACTION_SIZE
        )
        for i in range(NUMBER_OF_AGENTS)
    }

    critic = CentralCritic(state_size=GLOBAL_STATE_SIZE)

    trainer = MAPPOTrainer(
        actors=actors,
        critic=critic,
        epochs=2,
        device="cpu"
    )

    recording_trainer = RecordingTrainer(trainer)

    cyborg = create_cyborg_environment(
        steps=5,
        seed=SEED
    )

    runner = CAGE4MAPPOEnvironmentRunner(
        cyborg=cyborg,
        actors=actors,
        trainer=recording_trainer,
        max_steps=5,
        device="cpu"
    )

    result = runner.run_episode(seed=SEED)

    print("Episode steps:", result["episode_steps"])
    print("Episode terminated:", result["episode_done"])
    print("Episode truncated:", result["truncated"])

    assert result["episode_done"] is True
    assert result["truncated"] is False

    print("[PASS] Episode naturally terminated")

    assert recording_trainer.received_next_state is None

    print("[PASS] No final-state bootstrap was passed to trainer")

    print("\n===================================")
    print(" NATURAL TERMINATION TEST PASSED")
    print("===================================")


if __name__ == "__main__":
    main()
