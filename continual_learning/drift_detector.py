
from datetime import datetime, timezone

from river import drift


class ConceptDriftDetector:
    """
    ADWIN-based concept drift detector for SAGE-Defence.

    Monitors numerical performance or error streams independently
    for each agent and metric.

    This module detects statistical changes in the monitored
    stream. It does not independently identify cyberattacks.
    """

    def __init__(self, delta=0.002):

        if not isinstance(delta, (int, float)) or isinstance(delta, bool):
            raise TypeError("delta must be a numeric value")

        if not 0 < delta < 1:
            raise ValueError("delta must be between 0 and 1")

        self.delta = float(delta)

        self.detectors = {}
        self.observation_counts = {}
        self.drift_events = []

    def _get_detector(self, stream_id):

        if not isinstance(stream_id, str) or not stream_id.strip():
            raise ValueError("stream_id must be a non-empty string")

        if stream_id not in self.detectors:
            self.detectors[stream_id] = drift.ADWIN(delta=self.delta)
            self.observation_counts[stream_id] = 0

        return self.detectors[stream_id]

    def update(self, stream_id, value):

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("value must be numeric")

        if not float("-inf") < float(value) < float("inf"):
            raise ValueError("value must be finite")

        detector = self._get_detector(stream_id)

        detector.update(float(value))
        self.observation_counts[stream_id] += 1

        drift_detected = detector.drift_detected

        event = None

        if drift_detected:

            event = {
                "event_id": f"DRIFT-{len(self.drift_events) + 1:05d}",
                "stream_id": stream_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "observation_count": self.observation_counts[stream_id],
                "observed_value": float(value),
                "estimated_mean": float(detector.estimation),
                "window_width": int(detector.width),
                "delta": self.delta,
                "detector": "ADWIN"
            }

            self.drift_events.append(event)

        return {
            "stream_id": stream_id,
            "value": float(value),
            "observation_count": self.observation_counts[stream_id],
            "drift_detected": drift_detected,
            "drift_event": event
        }

    def get_drift_events(self, stream_id=None):

        if stream_id is None:
            return list(self.drift_events)

        return [
            event.copy()
            for event in self.drift_events
            if event["stream_id"] == stream_id
        ]

    def reset(self, stream_id=None):

        if stream_id is None:
            self.detectors.clear()
            self.observation_counts.clear()
            self.drift_events.clear()
            return

        self.detectors.pop(stream_id, None)
        self.observation_counts.pop(stream_id, None)

        self.drift_events = [
            event for event in self.drift_events
            if event["stream_id"] != stream_id
        ]
