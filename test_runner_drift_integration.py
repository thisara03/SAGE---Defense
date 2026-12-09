
import numpy as np

from mappo.actor_network import ActorNetwork
from mappo.central_critic import CentralCritic
from mappo.trainer import MAPPOTrainer
from mappo.environment_runner import CAGE4MAPPOEnvironmentRunner

from continual_learning.continual_learning_manager import (
    ContinualLearningManager
)
from continual_learning.drift_detector import ConceptDriftDetector


def create_test_runner():
    observation_size = 16
    action_size = 8
    global_state_size = observation_size * 5

    actors = {
        f"blue_agent_{i}": ActorNetwork(
            observation_size,
            action_size
        )
        for i in range(5)
    }

    critic = CentralCritic(global_state_size)

    trainer = MAPPOTrainer(
        actors=actors,
        critic=critic,
        epochs=2
    )

    manager = ContinualLearningManager(
        replay_capacity=100,
        historical_ratio=0.5,
        seed=42
    )

    detector = ConceptDriftDetector(delta=0.002)

    runner = CAGE4MAPPOEnvironmentRunner(
        cyborg=None,
        actors=actors,
        trainer=trainer,
        max_steps=10,
        continual_learning_manager=manager,
        drift_detector=detector
    )

    return runner, manager


def create_experience(agent_name, index):
    return {
        "agent_name": agent_name,
        "observation": np.zeros(16, dtype=np.float32),
        "global_state": np.zeros(80, dtype=np.float32),
        "action": 0,
        "action_mask": np.array(
            [True, True, False, False, False, False, False, False]
        ),
        "log_prob": 0.0,
        "action_probs": np.array(
            [0.5, 0.5, 0, 0, 0, 0, 0, 0],
            dtype=np.float32
        ),
        "reward": float(index),
        "next_observation": np.zeros(16, dtype=np.float32),
        "next_global_state": np.zeros(80, dtype=np.float32),
        "done": False
    }


def test_drift_event_integration():
    runner, manager = create_test_runner()

    # 1. Store recent experiences for all five Blue agents.
    for agent_index in range(5):
        agent_name = f"blue_agent_{agent_index}"

        for experience_index in range(2):
            manager.add_experience(
                create_experience(agent_name, experience_index)
            )

    print("PASS: Test experiences stored")

    # 2. Create a controlled synthetic drift event.
    drift_event = {
        "event_id": "integration-test-drift-001",
        "stream_id": "blue_team_episode_reward",
        "timestamp": "2026-12-01T00:00:00+00:00",
        "detector": "ADWIN"
    }

    drift_result = {
        "drift_detected": True,
        "drift_event": drift_event,
        "stream_id": "blue_team_episode_reward",
        "value": -1.0
    }

    # 3. Process the drift event.
    result = runner.process_drift_event(drift_result)

    print("DRIFT PROCESSING RESULT:", result)

    assert isinstance(result, dict), (
        "Expected process_drift_event() to return a dictionary"
    )

    print("PASS: Drift event processing returned a result")

    # 4. Verify the adaptation request.
    assert len(manager.adaptation_requests) == 1, (
        f"Expected 1 adaptation request, got "
        f"{len(manager.adaptation_requests)}"
    )

    print("PASS: Adaptation request registered")

    # 5. Verify experience consolidation.
    statistics = manager.get_replay_statistics()

    print("REPLAY STATISTICS:", statistics)

    assert statistics["recent_count"] == 0, (
        "Recent replay buffer should be empty after consolidation"
    )

    assert statistics["historical_count"] == 10, (
        "Expected 10 historical experiences after consolidation"
    )

    print("PASS: Ten experiences consolidated into historical memory")

    # 6. Verify duplicate drift event protection.
    duplicate_result = runner.process_drift_event(drift_result)

    print("DUPLICATE PROCESSING RESULT:", duplicate_result)

    assert len(manager.adaptation_requests) == 1, (
        "Duplicate drift event created an additional adaptation request"
    )

    print("PASS: Duplicate drift event did not create another request")

    print("\nALL DRIFT INTEGRATION TESTS PASSED")


if __name__ == "__main__":
    test_drift_event_integration()
