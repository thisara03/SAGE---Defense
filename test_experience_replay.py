
from continual_learning.experience_replay import ExperienceReplay


def create_experience(index):

    return {
        "observation": [float(index), 0.5, 0.2],
        "action": index % 8,
        "reward": float(index % 5),
        "next_observation": [float(index + 1), 0.5, 0.2],
        "done": False
    }


def test_historical_storage():

    replay = ExperienceReplay(
        historical_capacity=10,
        recent_capacity=10,
        seed=42
    )

    replay.add_historical(create_experience(1))

    assert len(replay.historical_buffer) == 1
    assert len(replay.recent_buffer) == 0

    print("[PASS] Historical experience storage")


def test_recent_storage():

    replay = ExperienceReplay(
        historical_capacity=10,
        recent_capacity=10,
        seed=42
    )

    replay.add_recent(create_experience(1))

    assert len(replay.recent_buffer) == 1
    assert len(replay.historical_buffer) == 0

    print("[PASS] Recent experience storage")


def test_consolidation():

    replay = ExperienceReplay(
        historical_capacity=10,
        recent_capacity=10,
        seed=42
    )

    for i in range(5):
        replay.add_recent(create_experience(i))

    consolidated = replay.consolidate_recent(count=3)

    assert consolidated == 3
    assert len(replay.historical_buffer) == 3
    assert len(replay.recent_buffer) == 2

    assert all(
        item["buffer_type"] == "HISTORICAL"
        for item in replay.historical_buffer
    )

    print("[PASS] Recent-to-historical consolidation")


def test_balanced_sampling():

    replay = ExperienceReplay(
        historical_capacity=20,
        recent_capacity=20,
        historical_ratio=0.5,
        seed=42
    )

    for i in range(10):
        replay.add_historical(create_experience(i))

    for i in range(10, 20):
        replay.add_recent(create_experience(i))

    batch = replay.sample(batch_size=10)

    historical_count = sum(
        item["buffer_type"] == "HISTORICAL"
        for item in batch
    )

    recent_count = sum(
        item["buffer_type"] == "RECENT"
        for item in batch
    )

    assert len(batch) == 10
    assert historical_count == 5
    assert recent_count == 5

    print("[PASS] Balanced historical/recent sampling")


def test_capacity_limits():

    replay = ExperienceReplay(
        historical_capacity=3,
        recent_capacity=3,
        seed=42
    )

    for i in range(5):
        replay.add_historical(create_experience(i))
        replay.add_recent(create_experience(i + 10))

    assert len(replay.historical_buffer) == 3
    assert len(replay.recent_buffer) == 3

    assert replay.historical_buffer[0]["data"]["action"] == 2
    assert replay.recent_buffer[0]["data"]["action"] == (12 % 8)

    print("[PASS] Historical and recent capacity limits")


def test_sampling_reproducibility():

    replay_a = ExperienceReplay(seed=123)
    replay_b = ExperienceReplay(seed=123)

    for i in range(10):

        experience = create_experience(i)

        replay_a.add_historical(experience)
        replay_b.add_historical(experience)

    for i in range(10, 20):

        experience = create_experience(i)

        replay_a.add_recent(experience)
        replay_b.add_recent(experience)

    batch_a = replay_a.sample(8)
    batch_b = replay_b.sample(8)

    ids_a = [item["experience_id"] for item in batch_a]
    ids_b = [item["experience_id"] for item in batch_b]

    assert ids_a == ids_b

    print("[PASS] Reproducible replay sampling")


def test_statistics():

    replay = ExperienceReplay(
        historical_capacity=10,
        recent_capacity=10
    )

    replay.add_historical(create_experience(1))
    replay.add_recent(create_experience(2))

    stats = replay.get_statistics()

    assert stats["historical_count"] == 1
    assert stats["recent_count"] == 1
    assert stats["total_count"] == 2

    print("[PASS] Replay statistics")


def test_invalid_batch_size():

    replay = ExperienceReplay()

    invalid_values = [0, -1, 1.5, True]

    for value in invalid_values:

        try:
            replay.sample(value)

        except ValueError:
            continue

        else:
            raise AssertionError(
                f"Invalid batch size accepted: {value}"
            )

    print("[PASS] Invalid batch-size validation")


def main():

    print("\n======================================")
    print(" SAGE-DEFENCE EXPERIENCE REPLAY TEST")
    print("======================================\n")

    test_historical_storage()
    test_recent_storage()
    test_consolidation()
    test_balanced_sampling()
    test_capacity_limits()
    test_sampling_reproducibility()
    test_statistics()
    test_invalid_batch_size()

    print("\n======================================")
    print(" ALL EXPERIENCE REPLAY TESTS PASSED")
    print("======================================")


if __name__ == "__main__":
    main()
