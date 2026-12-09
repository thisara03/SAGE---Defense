
import random
from copy import deepcopy


class ExperienceReplay:
    """
    SAGE-Defence Balanced Experience Replay.

    Maintains historical and recent experience buffers.
    Supports agent-specific sampling and historical-only
    sampling for continual-learning rehearsal.
    """

    REQUIRED_FIELDS = {
        "observation",
        "action",
        "reward",
        "next_observation",
        "done"
    }

    def __init__(
        self,
        historical_capacity=1000,
        recent_capacity=1000,
        historical_ratio=0.5,
        seed=None
    ):

        if (
            isinstance(historical_capacity, bool)
            or not isinstance(historical_capacity, int)
            or historical_capacity <= 0
        ):
            raise ValueError(
                "historical_capacity must be a positive integer"
            )

        if (
            isinstance(recent_capacity, bool)
            or not isinstance(recent_capacity, int)
            or recent_capacity <= 0
        ):
            raise ValueError(
                "recent_capacity must be a positive integer"
            )

        if (
            isinstance(historical_ratio, bool)
            or not isinstance(historical_ratio, (int, float))
            or not 0.0 <= historical_ratio <= 1.0
        ):
            raise ValueError(
                "historical_ratio must be between 0 and 1"
            )

        self.historical_capacity = historical_capacity
        self.recent_capacity = recent_capacity
        self.historical_ratio = float(historical_ratio)

        self.historical_buffer = []
        self.recent_buffer = []

        self.experience_counter = 0

        self.random_generator = random.Random(seed)

    def _validate_experience(self, experience):

        if not isinstance(experience, dict):
            raise TypeError(
                "Experience must be a dictionary"
            )

        missing_fields = (
            self.REQUIRED_FIELDS - set(experience.keys())
        )

        if missing_fields:
            raise ValueError(
                f"Missing experience fields: {sorted(missing_fields)}"
            )

        reward = experience["reward"]

        if (
            isinstance(reward, bool)
            or not isinstance(reward, (int, float))
        ):
            raise TypeError(
                "Experience reward must be numeric"
            )

        if not isinstance(experience["done"], bool):
            raise TypeError(
                "Experience done must be boolean"
            )

    def add_recent(self, experience):

        self._validate_experience(experience)

        self.experience_counter += 1

        stored_experience = {
            "experience_id": (
                f"EXP-{self.experience_counter:06d}"
            ),
            "buffer_type": "RECENT",
            "data": deepcopy(experience)
        }

        self.recent_buffer.append(stored_experience)

        if len(self.recent_buffer) > self.recent_capacity:
            self.recent_buffer.pop(0)

        return deepcopy(stored_experience)

    def consolidate_recent(self, count=None):
        """
        Move recent experiences into historical replay storage.
        """

        if count is None:
            count = len(self.recent_buffer)

        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or count < 0
        ):
            raise ValueError(
                "count must be a non-negative integer"
            )

        count = min(count, len(self.recent_buffer))

        if count == 0:
            return 0

        experiences_to_consolidate = self.recent_buffer[:count]

        for experience in experiences_to_consolidate:

            historical_experience = deepcopy(experience)

            historical_experience["buffer_type"] = "HISTORICAL"

            self.historical_buffer.append(
                historical_experience
            )

        self.recent_buffer = self.recent_buffer[count:]

        overflow = (
            len(self.historical_buffer)
            - self.historical_capacity
        )

        if overflow > 0:
            self.historical_buffer = (
                self.historical_buffer[overflow:]
            )

        return count

    def add_historical(self, experience):

        self._validate_experience(experience)

        self.experience_counter += 1

        stored_experience = {
            "experience_id": (
                f"EXP-{self.experience_counter:06d}"
            ),
            "buffer_type": "HISTORICAL",
            "data": deepcopy(experience)
        }

        self.historical_buffer.append(stored_experience)

        if len(self.historical_buffer) > self.historical_capacity:
            self.historical_buffer.pop(0)

        return deepcopy(stored_experience)

    def sample_historical(self, batch_size, agent_name=None):
        """
        Sample only consolidated historical experiences.

        Optionally restrict sampling to one Blue agent.
        Recent experiences are never included.
        """

        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size <= 0
        ):
            raise ValueError(
                "batch_size must be a positive integer"
            )

        if agent_name is not None and (
            not isinstance(agent_name, str)
            or not agent_name.strip()
        ):
            raise ValueError(
                "agent_name must be a non-empty string"
            )

        historical_source = self.historical_buffer

        if agent_name is not None:
            historical_source = [
                item for item in self.historical_buffer
                if item["data"].get("agent_name") == agent_name
            ]

        actual_batch_size = min(
            batch_size,
            len(historical_source)
        )

        if actual_batch_size == 0:
            return []

        batch = self.random_generator.sample(
            historical_source,
            actual_batch_size
        )

        return deepcopy(batch)

    def sample(self, batch_size, agent_name=None):

        if (
            isinstance(batch_size, bool)
            or not isinstance(batch_size, int)
            or batch_size <= 0
        ):
            raise ValueError(
                "batch_size must be a positive integer"
            )

        if agent_name is not None and (
            not isinstance(agent_name, str) or not agent_name.strip()
        ):
            raise ValueError(
                "agent_name must be a non-empty string"
            )

        historical_source = self.historical_buffer
        recent_source = self.recent_buffer

        if agent_name is not None:

            historical_source = [
                item for item in self.historical_buffer
                if item["data"].get("agent_name") == agent_name
            ]

            recent_source = [
                item for item in self.recent_buffer
                if item["data"].get("agent_name") == agent_name
            ]

        historical_available = len(historical_source)
        recent_available = len(recent_source)

        total_available = (
            historical_available + recent_available
        )

        if total_available == 0:
            return []

        actual_batch_size = min(
            batch_size,
            total_available
        )

        historical_count = round(
            actual_batch_size * self.historical_ratio
        )

        recent_count = (
            actual_batch_size - historical_count
        )

        historical_count = min(
            historical_count,
            historical_available
        )

        recent_count = min(
            recent_count,
            recent_available
        )

        remaining = actual_batch_size - (
            historical_count + recent_count
        )

        if remaining > 0:

            extra_historical = min(
                remaining,
                historical_available - historical_count
            )

            historical_count += extra_historical
            remaining -= extra_historical

        if remaining > 0:

            extra_recent = min(
                remaining,
                recent_available - recent_count
            )

            recent_count += extra_recent

        historical_samples = (
            self.random_generator.sample(
                historical_source,
                historical_count
            )
            if historical_count else []
        )

        recent_samples = (
            self.random_generator.sample(
                recent_source,
                recent_count
            )
            if recent_count else []
        )

        batch = historical_samples + recent_samples

        self.random_generator.shuffle(batch)

        return deepcopy(batch)

    def get_statistics(self):

        total = (
            len(self.historical_buffer)
            + len(self.recent_buffer)
        )

        return {
            "historical_count": len(self.historical_buffer),
            "recent_count": len(self.recent_buffer),
            "total_count": total,
            "historical_capacity": self.historical_capacity,
            "recent_capacity": self.recent_capacity,
            "historical_ratio": self.historical_ratio,
            "experience_counter": self.experience_counter
        }

    def clear(self):

        self.historical_buffer.clear()
        self.recent_buffer.clear()

        self.experience_counter = 0

    def __len__(self):

        return (
            len(self.historical_buffer)
            + len(self.recent_buffer)
        )
