
from continual_learning.continual_learning_manager import (
    ContinualLearningManager
)


def create_drift_event(event_id="DRIFT-00001"):
    return {
        "event_id": event_id,
        "stream_id": "agent_0_reward",
        "timestamp": "2026-11-30T00:00:00+00:00",
        "detector": "ADWIN"
    }


def create_experience(reward=1.0):
    return {
        "observation": [0.1, 0.2],
        "action": 1,
        "reward": reward,
        "next_observation": [0.2, 0.3],
        "done": False
    }


def test_initialization():
    manager = ContinualLearningManager()

    assert manager.replay_capacity == 1000
    assert len(manager.adaptation_requests) == 0
    assert len(manager.experience_buffer) == 0

    print("PASS: Manager initialization")


def test_invalid_replay_capacity():
    for capacity in [0, -1, True, 1.5]:
        try:
            ContinualLearningManager(replay_capacity=capacity)
        except ValueError:
            continue
        else:
            raise AssertionError(
                f"Invalid capacity accepted: {capacity}"
            )

    print("PASS: Invalid replay capacity rejected")


def test_drift_event_handling():
    manager = ContinualLearningManager()

    result = manager.handle_drift_event(
        create_drift_event()
    )

    assert result["accepted"] is True
    assert result["adaptation_request"]["status"] == "PENDING"
    assert len(manager.adaptation_requests) == 1

    print("PASS: Drift event creates adaptation request")


def test_duplicate_drift_event():
    manager = ContinualLearningManager()

    manager.handle_drift_event(create_drift_event())

    result = manager.handle_drift_event(create_drift_event())

    assert result["accepted"] is False
    assert len(manager.adaptation_requests) == 1

    print("PASS: Duplicate drift event rejected")


def test_invalid_drift_event():
    manager = ContinualLearningManager()

    try:
        manager.handle_drift_event({"event_id": "DRIFT-00001"})
    except ValueError:
        pass
    else:
        raise AssertionError("Incomplete drift event accepted")

    print("PASS: Invalid drift event rejected")


def test_experience_storage():
    manager = ContinualLearningManager()

    stored = manager.add_experience(create_experience())

    assert stored["experience_id"] == "EXP-000001"
    assert len(manager.experience_buffer) == 1

    print("PASS: Experience storage")


def test_invalid_experience():
    manager = ContinualLearningManager()

    try:
        manager.add_experience({"observation": [0.1]})
    except ValueError:
        pass
    else:
        raise AssertionError("Incomplete experience accepted")

    print("PASS: Invalid experience rejected")


def test_replay_capacity():
    manager = ContinualLearningManager(replay_capacity=3)

    for reward in [1, 2, 3, 4, 5]:
        manager.add_experience(create_experience(reward))

    assert len(manager.experience_buffer) == 3

    rewards = [
        item["data"]["reward"]
        for item in manager.get_replay_batch(3)
    ]

    assert rewards == [3, 4, 5]

    print("PASS: Replay capacity and oldest experience removal")


def test_replay_batch_validation():
    manager = ContinualLearningManager()

    for batch_size in [0, -1, True, 1.5]:
        try:
            manager.get_replay_batch(batch_size)
        except ValueError:
            continue
        else:
            raise AssertionError(
                f"Invalid batch size accepted: {batch_size}"
            )

    print("PASS: Invalid replay batch size rejected")


def test_candidate_policy_registration():
    manager = ContinualLearningManager()

    result = manager.handle_drift_event(create_drift_event())
    request_id = result["adaptation_request"]["request_id"]

    request = manager.register_candidate_policy(
        request_id,
        "MAPPO-CANDIDATE-001"
    )

    assert request["status"] == "AWAITING_VALIDATION"
    assert request["candidate_policy"] == "MAPPO-CANDIDATE-001"

    print("PASS: Candidate policy registration")


def test_unvalidated_policy_promotion_rejected():
    manager = ContinualLearningManager()

    result = manager.handle_drift_event(create_drift_event())
    request_id = result["adaptation_request"]["request_id"]

    manager.register_candidate_policy(
        request_id,
        "MAPPO-CANDIDATE-001"
    )

    try:
        manager.promote_policy(request_id)
    except ValueError:
        pass
    else:
        raise AssertionError("Unvalidated policy was promoted")

    print("PASS: Unvalidated policy promotion rejected")


def test_approved_policy_promotion():
    manager = ContinualLearningManager()

    result = manager.handle_drift_event(create_drift_event())
    request_id = result["adaptation_request"]["request_id"]

    manager.register_candidate_policy(
        request_id,
        "MAPPO-CANDIDATE-001"
    )

    manager.record_validation(request_id, True)

    policy = manager.promote_policy(request_id)

    assert policy["policy_id"] == "MAPPO-CANDIDATE-001"
    assert policy["status"] == "PROMOTION_RECORDED"

    print("PASS: Validated policy promotion recorded")


def test_rejected_policy_cannot_be_promoted():
    manager = ContinualLearningManager()

    result = manager.handle_drift_event(create_drift_event())
    request_id = result["adaptation_request"]["request_id"]

    manager.register_candidate_policy(
        request_id,
        "MAPPO-CANDIDATE-002"
    )

    manager.record_validation(request_id, False)

    try:
        manager.promote_policy(request_id)
    except ValueError:
        pass
    else:
        raise AssertionError("Rejected policy was promoted")

    print("PASS: Rejected policy promotion prevented")


def test_duplicate_validation_rejected():
    manager = ContinualLearningManager()

    result = manager.handle_drift_event(create_drift_event())
    request_id = result["adaptation_request"]["request_id"]

    manager.register_candidate_policy(
        request_id,
        "MAPPO-CANDIDATE-001"
    )

    manager.record_validation(request_id, True)

    try:
        manager.record_validation(request_id, True)
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicate validation accepted")

    print("PASS: Duplicate validation rejected")


def test_history_and_reset():
    manager = ContinualLearningManager()

    manager.handle_drift_event(create_drift_event())
    manager.add_experience(create_experience())

    assert len(manager.get_adaptation_history()) == 1

    manager.reset()

    assert len(manager.adaptation_requests) == 0
    assert len(manager.experience_buffer) == 0
    assert len(manager.policy_history) == 0
    assert len(manager.processed_drift_events) == 0

    print("PASS: History and reset")


if __name__ == "__main__":

    test_initialization()
    test_invalid_replay_capacity()
    test_drift_event_handling()
    test_duplicate_drift_event()
    test_invalid_drift_event()
    test_experience_storage()
    test_invalid_experience()
    test_replay_capacity()
    test_replay_batch_validation()
    test_candidate_policy_registration()
    test_unvalidated_policy_promotion_rejected()
    test_approved_policy_promotion()
    test_rejected_policy_cannot_be_promoted()
    test_duplicate_validation_rejected()
    test_history_and_reset()

    print("\nAll Continual Learning Manager tests passed.")
