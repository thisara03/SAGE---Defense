from datetime import datetime, timezone
from copy import deepcopy

from continual_learning.experience_replay import ExperienceReplay


class ContinualLearningManager:
    """
    SAGE-Defence Continual Learning Manager.

    Coordinates:
    - Drift-triggered adaptation requests
    - Recent and historical experience storage
    - Experience replay and consolidation
    - Candidate policy validation and promotion decisions

    This manager does not directly train MAPPO policies
    or execute defensive actions.
    """

    def __init__(
        self,
        replay_capacity=1000,
        historical_ratio=0.5,
        seed=None
    ):
        if (
            isinstance(replay_capacity, bool)
            or not isinstance(replay_capacity, int)
            or replay_capacity <= 0
        ):
            raise ValueError("replay_capacity must be a positive integer")

        self.replay_capacity = replay_capacity

        self.adaptation_requests = []
        self.experience_buffer = []
        self.policy_history = []

        self.processed_drift_events = set()

        # Integrated historical and recent experience replay
        self.experience_replay = ExperienceReplay(
            historical_capacity=replay_capacity,
            recent_capacity=replay_capacity,
            historical_ratio=historical_ratio,
            seed=seed
        )

    def handle_drift_event(self, drift_event):

        if not isinstance(drift_event, dict):
            raise TypeError("Drift event must be a dictionary")

        required_fields = [
            "event_id",
            "stream_id",
            "timestamp",
            "detector"
        ]

        for field in required_fields:
            if field not in drift_event:
                raise ValueError(
                    f"Missing drift event field: {field}"
                )

        event_id = drift_event["event_id"]

        if not isinstance(event_id, str) or not event_id.strip():
            raise ValueError("Invalid drift event ID")

        if event_id in self.processed_drift_events:
            return {
                "accepted": False,
                "reason": "Duplicate drift event",
                "adaptation_request": None
            }

        if drift_event["detector"] != "ADWIN":
            raise ValueError("Unsupported drift detector")

        request = {
            "request_id": f"ADAPT-{len(self.adaptation_requests) + 1:05d}",
            "drift_event_id": event_id,
            "stream_id": drift_event["stream_id"],
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "PENDING",
            "reason": "Concept drift detected; adaptation review required",
            "candidate_policy": None,
            "validation_status": "NOT_STARTED",
            "promotion_status": "NOT_PROMOTED"
        }

        self.processed_drift_events.add(event_id)
        self.adaptation_requests.append(request)

        return {
            "accepted": True,
            "reason": "Drift event accepted",
            "adaptation_request": deepcopy(request)
        }

    def add_experience(self, experience):

        if not isinstance(experience, dict):
            raise TypeError("Experience must be a dictionary")

        required_fields = [
            "observation",
            "action",
            "reward",
            "next_observation",
            "done"
        ]

        for field in required_fields:
            if field not in experience:
                raise ValueError(
                    f"Missing experience field: {field}"
                )

        if isinstance(experience["reward"], bool) or not isinstance(
            experience["reward"], (int, float)
        ):
            raise TypeError("Experience reward must be numeric")

        if not isinstance(experience["done"], bool):
            raise TypeError("Experience done must be boolean")

        # Preserve the original manager storage interface
        stored_experience = {
            "experience_id": f"EXP-{len(self.experience_buffer) + 1:06d}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "data": deepcopy(experience)
        }

        self.experience_buffer.append(stored_experience)

        if len(self.experience_buffer) > self.replay_capacity:
            self.experience_buffer.pop(0)

        # Store the same experience in the recent replay buffer
        self.experience_replay.add_recent(experience)

        return deepcopy(stored_experience)

    def get_replay_batch(self, batch_size):

        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size <= 0
        ):
            raise ValueError("batch_size must be a positive integer")

        # Backward-compatible chronological retrieval
        batch = self.experience_buffer[-batch_size:]

        return deepcopy(batch)

    def sample_replay_batch(self, batch_size):
        """Sample a balanced batch from historical and recent experiences.

        The underlying ExperienceReplay component enforces batch-size
        validation, historical/recent balance, and deep-copy semantics.
        """

        return self.experience_replay.sample(batch_size)

    def consolidate_experiences(self, count=None):
        """
        Move recent experiences into historical replay storage.
        """

        return self.experience_replay.consolidate_recent(count)

    def sample_agent_replay_batch(self, agent_name, batch_size):
        """
        Sample balanced historical and recent experiences
        belonging exclusively to one Blue agent.
        """

        if (
            not isinstance(agent_name, str)
            or not agent_name.strip()
        ):
            raise ValueError("Invalid agent name")

        return self.experience_replay.sample(
            batch_size,
            agent_name=agent_name
        )

    def sample_historical_agent_batch(self, agent_name, batch_size):
        """
        Sample consolidated historical experiences
        belonging exclusively to one Blue agent.

        Recent experiences are never included.
        """

        if (
            not isinstance(agent_name, str)
            or not agent_name.strip()
        ):
            raise ValueError("Invalid agent name")

        return self.experience_replay.sample_historical(
            batch_size,
            agent_name=agent_name
        )

    def get_replay_statistics(self):
        """
        Return historical and recent replay-buffer statistics.
        """

        return self.experience_replay.get_statistics()

    def register_candidate_policy(self, request_id, candidate_policy_id):

        request = self._find_request(request_id)

        if request["status"] != "PENDING":
            raise ValueError("Adaptation request is not pending")

        if (
            not isinstance(candidate_policy_id, str)
            or not candidate_policy_id.strip()
        ):
            raise ValueError("Invalid candidate policy ID")

        request["candidate_policy"] = candidate_policy_id
        request["status"] = "AWAITING_VALIDATION"

        return deepcopy(request)

    def record_validation(self, request_id, approved):

        if not isinstance(approved, bool):
            raise TypeError("approved must be boolean")

        request = self._find_request(request_id)

        if request["status"] != "AWAITING_VALIDATION":
            raise ValueError("Candidate is not awaiting validation")

        request["validation_status"] = (
            "APPROVED" if approved else "REJECTED"
        )

        request["status"] = (
            "READY_FOR_PROMOTION" if approved else "REJECTED"
        )

        return deepcopy(request)

    def _snapshot_promotion_state(self):
        """
        Capture continual-learning state before policy promotion.

        This snapshot allows the controller to restore the original
        request and policy history if cross-manager promotion fails.
        """

        return {
            "adaptation_requests": deepcopy(
                self.adaptation_requests
            ),
            "policy_history": deepcopy(
                self.policy_history
            ),
        }

    def _restore_promotion_state(self, snapshot):
        """
        Restore continual-learning state after failed promotion.
        """

        if not isinstance(snapshot, dict):
            raise ValueError(
                "Invalid continual-learning promotion snapshot."
            )

        required_keys = {
            "adaptation_requests",
            "policy_history",
        }

        if not required_keys.issubset(snapshot):
            raise ValueError(
                "Incomplete continual-learning promotion snapshot."
            )

        self.adaptation_requests = deepcopy(
            snapshot["adaptation_requests"]
        )

        self.policy_history = deepcopy(
            snapshot["policy_history"]
        )

    def promote_policy(self, request_id):

        request = self._find_request(request_id)

        if request["status"] != "READY_FOR_PROMOTION":
            raise ValueError(
                "Policy cannot be promoted without validation approval"
            )

        # Records a promotion decision only.
        # Actual MAPPO checkpoint activation is handled separately.

        policy_record = {
            "policy_id": request["candidate_policy"],
            "request_id": request_id,
            "promoted_at": datetime.now(timezone.utc).isoformat(),
            "status": "PROMOTION_RECORDED"
        }

        self.policy_history.append(policy_record)

        request["status"] = "PROMOTION_RECORDED"
        request["promotion_status"] = "PROMOTION_RECORDED"

        return deepcopy(policy_record)

    def _find_request(self, request_id):

        for request in self.adaptation_requests:
            if request["request_id"] == request_id:
                return request

        raise ValueError("Adaptation request not found")

    def get_adaptation_history(self):

        return deepcopy(self.adaptation_requests)

    def get_policy_history(self):

        return deepcopy(self.policy_history)

    def reset(self):

        self.adaptation_requests.clear()
        self.experience_buffer.clear()
        self.policy_history.clear()
        self.processed_drift_events.clear()

        self.experience_replay.clear()
