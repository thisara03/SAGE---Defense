
from continual_learning.drift_detector import ConceptDriftDetector


def test_initialization():
    detector = ConceptDriftDetector()

    assert detector.delta == 0.002
    assert len(detector.detectors) == 0

    print("PASS: Detector initialization")


def test_stable_stream():
    detector = ConceptDriftDetector()

    for _ in range(100):
        result = detector.update("agent_0_reward", 0.1)

    assert result["drift_detected"] is False
    assert result["observation_count"] == 100

    print("PASS: Stable stream monitoring")


def test_drift_detection():
    detector = ConceptDriftDetector(delta=0.01)

    # Initial stable performance stream.
    for _ in range(500):
        detector.update("agent_0_reward", 0.1)

    # Simulate a significant performance distribution change.
    detected = False

    for _ in range(500):
        result = detector.update("agent_0_reward", 0.9)

        if result["drift_detected"]:
            detected = True
            break

    assert detected is True

    print("PASS: Distribution change detected")


def test_separate_streams():
    detector = ConceptDriftDetector()

    detector.update("agent_0_reward", 0.1)
    detector.update("agent_1_reward", 0.9)

    assert "agent_0_reward" in detector.detectors
    assert "agent_1_reward" in detector.detectors

    assert (
        detector.observation_counts["agent_0_reward"] == 1
    )

    assert (
        detector.observation_counts["agent_1_reward"] == 1
    )

    print("PASS: Independent stream monitoring")


def test_invalid_stream_id():
    detector = ConceptDriftDetector()

    try:
        detector.update("", 0.1)
    except ValueError:
        print("PASS: Empty stream ID rejected")
    else:
        raise AssertionError("Empty stream ID was accepted")


def test_invalid_values():
    detector = ConceptDriftDetector()

    invalid_values = [
        "invalid",
        True,
        float("nan"),
        float("inf"),
        float("-inf")
    ]

    for value in invalid_values:
        try:
            detector.update("agent_0_reward", value)
        except (TypeError, ValueError):
            continue
        else:
            raise AssertionError(
                f"Invalid value accepted: {value}"
            )

    print("PASS: Invalid measurements rejected")


def test_drift_event_history():
    detector = ConceptDriftDetector(delta=0.01)

    for _ in range(500):
        detector.update("agent_0_reward", 0.1)

    for _ in range(500):
        detector.update("agent_0_reward", 0.9)

    events = detector.get_drift_events()

    assert len(events) >= 1
    assert events[0]["detector"] == "ADWIN"
    assert events[0]["stream_id"] == "agent_0_reward"

    print("PASS: Drift event history recorded")


def test_stream_reset():
    detector = ConceptDriftDetector()

    detector.update("agent_0_reward", 0.1)
    detector.update("agent_1_reward", 0.2)

    detector.reset("agent_0_reward")

    assert "agent_0_reward" not in detector.detectors
    assert "agent_1_reward" in detector.detectors

    print("PASS: Individual stream reset")


def test_complete_reset():
    detector = ConceptDriftDetector()

    detector.update("agent_0_reward", 0.1)
    detector.update("agent_1_reward", 0.2)

    detector.reset()

    assert len(detector.detectors) == 0
    assert len(detector.observation_counts) == 0
    assert len(detector.drift_events) == 0

    print("PASS: Complete detector reset")


def test_invalid_delta():
    invalid_deltas = [0, 1, -0.1, 1.5, True]

    for delta in invalid_deltas:
        try:
            ConceptDriftDetector(delta=delta)
        except (TypeError, ValueError):
            continue
        else:
            raise AssertionError(
                f"Invalid delta accepted: {delta}"
            )

    print("PASS: Invalid ADWIN delta rejected")


if __name__ == "__main__":

    test_initialization()
    test_stable_stream()
    test_drift_detection()
    test_separate_streams()
    test_invalid_stream_id()
    test_invalid_values()
    test_drift_event_history()
    test_stream_reset()
    test_complete_reset()
    test_invalid_delta()

    print("\nAll Concept Drift Detector tests passed.")
