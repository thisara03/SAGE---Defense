"""Per-agent, episode-scoped memory for sparse CAGE4 observations."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional

import numpy as np


DEFAULT_HOST_RECORD_KEYS = frozenset({
    "System info",
    "Interface",
    "Sessions",
    "Processes",
    "User Info",
})

DEFAULT_RESULT_KEYS = frozenset({"success", "action"})


@dataclass
class _AgentMemory:
    hosts: Dict[str, dict] = field(default_factory=dict)
    host_last_seen_step: Dict[str, int] = field(default_factory=dict)
    host_field_last_seen_step: Dict[str, Dict[str, int]] = field(default_factory=dict)
    observation_step: int = 0
    raw_observation_count: int = 0
    host_update_count: int = 0
    latest_success: Optional[str] = None
    latest_action: Optional[str] = None


class ObservationMemory:

    def __init__(
        self,
        agent_names: Iterable[str],
        adapter: Any,
        host_record_keys=DEFAULT_HOST_RECORD_KEYS,
        result_keys=DEFAULT_RESULT_KEYS,
    ):
        names = tuple(agent_names)

        if not names or any(
            not isinstance(name, str) or not name for name in names
        ):
            raise ValueError("agent_names must contain non-empty strings")

        if len(set(names)) != len(names):
            raise ValueError("agent_names must be unique")

        if adapter is None or not callable(
            getattr(adapter, "extract_features", None)
        ):
            raise TypeError(
                "adapter must provide extract_features(observation)"
            )

        self.agent_names = names
        self.adapter = adapter
        self.host_record_keys = frozenset(host_record_keys)
        self.result_keys = frozenset(result_keys)
        self._memories = {
            name: _AgentMemory() for name in names
        }

        feature_names = getattr(adapter, "feature_names", None)

        if feature_names is None:
            feature_names = getattr(adapter, "FEATURE_NAMES", None)

        if feature_names is None:
            raise ValueError(
                "adapter must expose feature_names or FEATURE_NAMES"
            )

        self.feature_size = len(feature_names)

        if self.feature_size <= 0:
            raise ValueError("adapter feature schema cannot be empty")

    @staticmethod
    def _unwrap(observation):
        data = (
            observation
            if isinstance(observation, dict)
            else getattr(observation, "data", None)
        )

        if not isinstance(data, dict):
            raise TypeError(
                "CAGE4 observation must be a dictionary "
                "or expose dict .data"
            )

        return data

    @staticmethod
    def _merge_mapping(existing, incoming):
        """Merge dictionaries; replace lists and scalars with new snapshots."""
        merged = deepcopy(existing)

        for key, value in incoming.items():
            if (
                isinstance(value, dict)
                and isinstance(merged.get(key), dict)
            ):
                merged[key] = ObservationMemory._merge_mapping(
                    merged[key], value
                )
            else:
                merged[key] = deepcopy(value)

        return merged

    def reset(self, agent_name=None):
        """Reset all agent memories or one selected agent."""
        if agent_name is None:
            self._memories = {
                name: _AgentMemory() for name in self.agent_names
            }
            return

        self._require_agent(agent_name)
        self._memories[agent_name] = _AgentMemory()

    def _require_agent(self, agent_name):
        if agent_name not in self._memories:
            raise KeyError(f"Unknown agent: {agent_name}")

        return self._memories[agent_name]

    def update(self, agent_name, observation):
        """Ingest a raw observation and encode accumulated host knowledge."""
        memory = self._require_agent(agent_name)
        data = self._unwrap(observation)

        memory.observation_step += 1
        memory.raw_observation_count += 1

        if "success" in data:
            memory.latest_success = str(data["success"])

        if "action" in data:
            memory.latest_action = str(data["action"])

        host_updates = 0

        for hostname, host_data in data.items():

            if hostname in self.result_keys:
                continue

            if not isinstance(host_data, dict):
                continue

            if not self.host_record_keys.intersection(host_data.keys()):
                continue

            previous = memory.hosts.get(hostname, {})

            memory.hosts[hostname] = self._merge_mapping(
                previous, host_data
            )

            memory.host_last_seen_step[hostname] = (
                memory.observation_step
            )

            # Track freshness independently for each supplied evidence group.
            # Omitted fields keep their previous timestamps; an explicitly
            # supplied empty list is still a fresh, authoritative snapshot.
            field_timestamps = (
                memory.host_field_last_seen_step.setdefault(hostname, {})
            )

            for field_name in self.host_record_keys:
                if field_name in host_data:
                    field_timestamps[field_name] = memory.observation_step

            host_updates += 1

        memory.host_update_count += host_updates

        features = np.asarray(
            self.adapter.extract_features(memory.hosts),
            dtype=np.float32,
        ).reshape(-1)

        if features.size != self.feature_size:
            raise ValueError(
                f"Adapter returned {features.size} features; "
                f"expected {self.feature_size}"
            )

        if not np.isfinite(features).all():
            raise ValueError(
                "Observation adapter returned non-finite features"
            )

        return features.copy()

    def snapshot(self, agent_name):
        """Return a defensive copy of known host records."""
        memory = self._require_agent(agent_name)
        return deepcopy(memory.hosts)

    def status(self, agent_name):
        """Return diagnostic metadata about observation freshness."""
        memory = self._require_agent(agent_name)

        ages = {
            hostname: memory.observation_step - last_seen
            for hostname, last_seen
            in memory.host_last_seen_step.items()
        }

        host_field_age_steps = {
            hostname: {
                field_name: memory.observation_step - last_seen
                for field_name, last_seen in field_timestamps.items()
            }
            for hostname, field_timestamps
            in memory.host_field_last_seen_step.items()
        }

        host_unobserved_fields = {
            hostname: sorted(
                self.host_record_keys - set(field_timestamps)
            )
            for hostname, field_timestamps
            in memory.host_field_last_seen_step.items()
        }

        return {
            "agent_name": agent_name,
            "observation_step": memory.observation_step,
            "raw_observation_count": memory.raw_observation_count,
            "host_update_count": memory.host_update_count,
            "known_host_count": len(memory.hosts),
            "latest_success": memory.latest_success,
            "latest_action": memory.latest_action,
            "host_age_steps": ages,
            "host_field_age_steps": host_field_age_steps,
            "host_unobserved_fields": host_unobserved_fields,
            "max_host_age_steps": max(ages.values(), default=None),
        }
