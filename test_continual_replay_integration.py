
from continual_learning.continual_learning_manager import (
    ContinualLearningManager
)


def create_experience(reward=1.0):
    return {
        "observation": [0.1, 0.2],
        "action": 1,
        "reward": reward,
        "next_observation": [0.2, 0.3],
        "done": False
    }


def test_recent_experience_integration():

    manager = ContinualLearningManager(seed=42)

    manager.add_experience(create_experience(1.0))
    manager.add_experience(create_experience(2.0))

    stats = manager.get_replay_statistics()

    assert stats["recent_count"] == 2
    assert stats["historical_count"] == 0

    print("PASS: Recent experience integration")


def test_experience_consolidation():

    manager = ContinualLearningManager(seed=42)

    for reward in [1.0, 2.0, 3.0]:
        manager.add_experience(create_experience(reward))

    consolidated = manager.consolidate_experiences()

    stats = manager.get_replay_statistics()

    assert consolidated == 3
    assert stats["historical_count"] == 3
    assert stats["recent_count"] == 0

    print("PASS: Recent-to-historical consolidation")


def test_balanced_replay_sampling():

    manager = ContinualLearningManager(
        historical_ratio=0.5,
        seed=42
    )

    for reward in [1.0, 2.0, 3.0, 4.0]:
        manager.add_experience(create_experience(reward))

    manager.consolidate_experiences()

    for reward in [5.0, 6.0, 7.0, 8.0]:
        manager.add_experience(create_experience(reward))

    batch = manager.sample_replay_batch(4)

    assert len(batch) == 4

    historical_count = sum(
        1 for item in batch
        if item["buffer_type"] == "HISTORICAL"
    )

    recent_count = sum(
        1 for item in batch
        if item["buffer_type"] == "RECENT"
    )

    assert historical_count == 2
    assert recent_count == 2

    print("PASS: Balanced historical/recent sampling")


def test_replay_statistics():

    manager = ContinualLearningManager(seed=42)

    for reward in [1.0, 2.0, 3.0]:
        manager.add_experience(create_experience(reward))

    manager.consolidate_experiences(count=2)

    stats = manager.get_replay_statistics()

    assert stats["historical_count"] == 2
    assert stats["recent_count"] == 1
    assert stats["total_count"] == 3

    print("PASS: Integrated replay statistics")


def test_replay_reset():

    manager = ContinualLearningManager(seed=42)

    for reward in [1.0, 2.0, 3.0]:
        manager.add_experience(create_experience(reward))

    manager.consolidate_experiences()

    manager.reset()

    stats = manager.get_replay_statistics()

    assert stats["historical_count"] == 0
    assert stats["recent_count"] == 0
    assert stats["total_count"] == 0

    print("PASS: Integrated replay reset")


if __name__ == "__main__":

    print("\n======================================")
    print(" SAGE-DEFENCE REPLAY INTEGRATION TEST")
    print("======================================\n")

    test_recent_experience_integration()
    test_experience_consolidation()
    test_balanced_replay_sampling()
    test_replay_statistics()
    test_replay_reset()

    print("\nALL REPLAY INTEGRATION TESTS PASSED")

