"""
Read-only multi-seed audit of the SAGE-Defence observation-memory pipeline.

This diagnostic loads the protected episode-20 checkpoint only to select
deterministic actions in CAGE4. It does not call trainer.update(), run_episode(),
train.py, or evaluate.py, and it never saves model weights.

Output:
    results/observation_memory_multiseed_audit_<timestamp>.json
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any
import sys

# Make the repository root importable when this file is launched directly
# with: python experiments\\observation_memory_multiseed_audit.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from environment.cyborg_setup import create_cyborg_environment
from mappo.actor_network import ActorNetwork
from mappo.central_critic import CentralCritic
from mappo.environment_runner import CAGE4MAPPOEnvironmentRunner
from mappo.trainer import MAPPOTrainer


CHECKPOINT_PATH = Path("sage_defence_checkpoint.pth")
OUTPUT_DIR = Path("results")

SEEDS = [100, 101, 102, 103, 104]
MAX_AUDIT_STEPS = 20
ENVIRONMENT_STEPS = 100
DEVICE = "cpu"

OBSERVATION_SIZE = 16
GLOBAL_STATE_SIZE = 80
ACTION_SIZE = 8


def values_equal(left: Any, right: Any) -> bool:
    """Compare nested values, including NumPy arrays and torch tensors."""

    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        try:
            return torch.equal(
                torch.as_tensor(left),
                torch.as_tensor(right),
            )
        except (TypeError, ValueError, RuntimeError):
            return False

    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        try:
            return bool(
                np.array_equal(
                    np.asarray(left),
                    np.asarray(right),
                    equal_nan=True,
                )
            )
        except (TypeError, ValueError):
            try:
                return bool(
                    np.array_equal(
                        np.asarray(left),
                        np.asarray(right),
                    )
                )
            except (TypeError, ValueError):
                return False

    if isinstance(left, dict) and isinstance(right, dict):
        return (
            left.keys() == right.keys()
            and all(
                values_equal(left[key], right[key])
                for key in left
            )
        )

    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return (
            len(left) == len(right)
            and all(
                values_equal(a, b)
                for a, b in zip(left, right)
            )
        )

    try:
        return bool(left == right)
    except (TypeError, ValueError):
        return False


def unwrap_observation(raw_observation: Any) -> dict:
    """Return the CAGE4 observation dictionary."""

    if isinstance(raw_observation, dict):
        return raw_observation

    data = getattr(raw_observation, "data", None)

    if isinstance(data, dict):
        return data

    raise TypeError(
        "CAGE4 observation must be a dictionary or expose dict .data"
    )


def extract_host_records(raw_observation: Any, host_record_keys: set) -> dict:
    """Select host entries from one raw CAGE4 observation."""

    data = unwrap_observation(raw_observation)

    return {
        hostname: record
        for hostname, record in data.items()
        if isinstance(record, dict)
        and bool(host_record_keys.intersection(record.keys()))
    }


def collect_empty_list_fields(value: Any, prefix: str = "") -> list[str]:
    """Find empty lists at any depth in an incoming host record."""

    found = []

    if isinstance(value, dict):
        for key, nested in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            found.extend(collect_empty_list_fields(nested, path))

    elif isinstance(value, list):
        if not value:
            found.append(prefix)
        else:
            for index, nested in enumerate(value):
                found.extend(
                    collect_empty_list_fields(nested, f"{prefix}[{index}]")
                )

    return found


def summarize_host_ages(age_map: dict) -> dict:
    """Summarize observed host ages without enforcing a TTL or policy rule."""

    ages = np.asarray(list(age_map.values()), dtype=np.int64)

    if ages.size == 0:
        return {
            "host_count": 0,
            "mean_age_steps": None,
            "median_age_steps": None,
            "p95_age_steps": None,
            "max_age_steps": None,
            "age_buckets": {
                "age_0": 0,
                "age_1_2": 0,
                "age_3_5": 0,
                "age_6_10": 0,
                "age_11_plus": 0,
            },
            "hosts_older_than": {
                "3_steps": 0,
                "5_steps": 0,
                "10_steps": 0,
            },
        }

    if np.any(ages < 0):
        raise ValueError("Host observation ages cannot be negative")

    return {
        "host_count": int(ages.size),
        "mean_age_steps": float(np.mean(ages)),
        "median_age_steps": float(np.median(ages)),
        "p95_age_steps": float(np.percentile(ages, 95)),
        "max_age_steps": int(np.max(ages)),
        "age_buckets": {
            "age_0": int(np.count_nonzero(ages == 0)),
            "age_1_2": int(np.count_nonzero((ages >= 1) & (ages <= 2))),
            "age_3_5": int(np.count_nonzero((ages >= 3) & (ages <= 5))),
            "age_6_10": int(np.count_nonzero((ages >= 6) & (ages <= 10))),
            "age_11_plus": int(np.count_nonzero(ages >= 11)),
        },
        "hosts_older_than": {
            "3_steps": int(np.count_nonzero(ages > 3)),
            "5_steps": int(np.count_nonzero(ages > 5)),
            "10_steps": int(np.count_nonzero(ages > 10)),
        },
    }


def summarize_field_ages(
    field_age_map: dict,
    unobserved_fields_by_host: dict,
    field_names: list[str],
) -> dict:
    """Summarize observed and never-observed ages separately per evidence field."""

    summaries = {}

    for field_name in field_names:
        observed_ages = {
            hostname: fields[field_name]
            for hostname, fields in field_age_map.items()
            if field_name in fields
        }
        unobserved_count = sum(
            field_name in fields
            for fields in unobserved_fields_by_host.values()
        )

        summaries[field_name] = {
            "observed_host_count": len(observed_ages),
            "never_observed_host_count": int(unobserved_count),
            "age_summary": summarize_host_ages(observed_ages),
        }

    return summaries


def clone_parameters(models: dict[str, torch.nn.Module]) -> dict:
    return {
        model_name: {
            name: parameter.detach().cpu().clone()
            for name, parameter in model.named_parameters()
        }
        for model_name, model in models.items()
    }


def parameters_unchanged(
    models: dict[str, torch.nn.Module],
    original: dict,
) -> bool:
    for model_name, model in models.items():
        current = dict(model.named_parameters())

        if current.keys() != original[model_name].keys():
            return False

        for name, parameter in current.items():
            if not torch.equal(
                parameter.detach().cpu(),
                original[model_name][name],
            ):
                return False

    return True


def load_models_and_trainer(agent_names: list[str]):
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Protected checkpoint not found: {CHECKPOINT_PATH.resolve()}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    checkpoint_episode = checkpoint.get("episode")

    if checkpoint_episode != 20:
        raise ValueError(
            "This diagnostic is configured for the protected episode-20 "
            f"checkpoint, but found episode {checkpoint_episode!r}."
        )

    if set(checkpoint.get("actors", {})) != set(agent_names):
        raise ValueError(
            "Checkpoint actor names do not match the runner's Blue agents."
        )

    actors = {
        name: ActorNetwork(
            OBSERVATION_SIZE,
            ACTION_SIZE,
        ).to(DEVICE)
        for name in agent_names
    }

    for name in agent_names:
        actors[name].load_state_dict(checkpoint["actors"][name])
        actors[name].eval()

    critic = CentralCritic(GLOBAL_STATE_SIZE).to(DEVICE)
    critic.load_state_dict(checkpoint["critic"])
    critic.eval()

    trainer = MAPPOTrainer(
        actors=actors,
        critic=critic,
    )

    models = {
        **{f"actor:{name}": actor for name, actor in actors.items()},
        "critic": critic,
    }

    original_parameters = clone_parameters(models)

    metadata = {
        "checkpoint_path": str(CHECKPOINT_PATH),
        "checkpoint_episode": checkpoint_episode,
        "checkpoint_seed": checkpoint.get("seed"),
    }

    return actors, critic, trainer, models, original_parameters, metadata


def audit_one_seed(
    seed: int,
    actors: dict,
    trainer: MAPPOTrainer,
) -> dict:
    agent_names = CAGE4MAPPOEnvironmentRunner.AGENT_NAMES

    cyborg = create_cyborg_environment(
        steps=ENVIRONMENT_STEPS,
        seed=seed,
    )

    runner = CAGE4MAPPOEnvironmentRunner(
        cyborg=cyborg,
        actors=actors,
        trainer=trainer,
        max_steps=MAX_AUDIT_STEPS,
        device=DEVICE,
    )

    # Begin a fresh environment episode and clear all agent memories.
    cyborg.reset(seed=seed)
    runner.observation_memory.reset()

    # Exactly one initial memory update per agent.
    observations = {
        agent: runner.get_agent_observation(agent)
        for agent in agent_names
    }

    agent_metrics = {}

    for agent in agent_names:
        status = runner.observation_memory.status(agent)

        agent_metrics[agent] = {
            "initial_known_hosts": status["known_host_count"],
            "host_records_processed": 0,
            "host_records_with_changed_fields": 0,
            "changed_host_field_count": 0,
            "new_host_count": 0,
            "removed_host_count": 0,
            "empty_list_field_count": 0,
            "feature_change_observation_count": 0,
            "known_host_reobservations": 0,
            "aged_host_refresh_count": 0,
            "field_post_initial_supplied_counts": {
                field: 0
                for field in sorted(runner.observation_memory.host_record_keys)
            },
            "field_post_initial_value_changed_counts": {
                field: 0
                for field in sorted(runner.observation_memory.host_record_keys)
            },
            "field_post_initial_value_unchanged_counts": {
                field: 0
                for field in sorted(runner.observation_memory.host_record_keys)
            },
            "field_post_initial_newly_observed_counts": {
                field: 0
                for field in sorted(runner.observation_memory.host_record_keys)
            },
            "freshness_by_observation_step": [],
            "action_counts": {},
        }

        agent_metrics[agent]["freshness_by_observation_step"].append({
            "observation_step": status["observation_step"],
            "host_age_summary": summarize_host_ages(
                status["host_age_steps"]
            ),
            "field_age_summary": summarize_field_ages(
                status["host_field_age_steps"],
                status["host_unobserved_fields"],
                sorted(runner.observation_memory.host_record_keys),
            ),
        })

    steps_completed = 0
    terminated = False

    for step_index in range(MAX_AUDIT_STEPS):
        # The same deterministic actor path is used across seeds.
        actions, selected = runner.select_actions(
            observations,
            deterministic=True,
        )

        for agent, selection in selected.items():
            action_name = selection["action_name"]
            counts = agent_metrics[agent]["action_counts"]
            counts[action_name] = counts.get(action_name, 0) + 1

        _, rewards, dones, infos = cyborg.parallel_step(actions)

        terminated = runner.check_episode_done(dones)

        next_observations = {}

        for agent in agent_names:
            memory = runner.observation_memory

            before = memory.snapshot(agent)
            previous_features = observations[agent].detach().cpu().clone()

            raw_observation = cyborg.get_observation(agent)
            incoming_records = extract_host_records(
                raw_observation,
                set(memory.host_record_keys),
            )

            # Capture previous ages before exactly one memory update.
            previous_ages = memory.status(agent)["host_age_steps"]

            # Update memory exactly once for this agent and simulation step.
            feature_array = memory.update(agent, raw_observation)

            current_status = memory.status(agent)
            metrics = agent_metrics[agent]
            metrics["known_host_reobservations"] += sum(
                hostname in before for hostname in incoming_records
            )
            metrics["aged_host_refresh_count"] += sum(
                previous_ages.get(hostname, 0) > 0
                for hostname in incoming_records
            )
            metrics["freshness_by_observation_step"].append({
                "observation_step": current_status["observation_step"],
                "host_age_summary": summarize_host_ages(
                    current_status["host_age_steps"]
                ),
                "field_age_summary": summarize_field_ages(
                    current_status["host_field_age_steps"],
                    current_status["host_unobserved_fields"],
                    sorted(memory.host_record_keys),
                ),
            })

            features = torch.as_tensor(
                feature_array,
                dtype=torch.float32,
                device=DEVICE,
            )

            if features.shape != (OBSERVATION_SIZE,):
                raise ValueError(
                    f"{agent} produced observation shape "
                    f"{tuple(features.shape)} instead of "
                    f"({OBSERVATION_SIZE},)"
                )

            if not torch.isfinite(features).all():
                raise ValueError(f"{agent} produced non-finite features")

            next_observations[agent] = features

            after = memory.snapshot(agent)

            new_hosts = set(after) - set(before)
            removed_hosts = set(before) - set(after)

            metrics = agent_metrics[agent]
            metrics["new_host_count"] += len(new_hosts)
            metrics["removed_host_count"] += len(removed_hosts)

            for hostname, incoming in incoming_records.items():
                metrics["host_records_processed"] += 1

                previous_record = before.get(hostname, {})
                record_changed = False

                for field, value in incoming.items():
                    if (
                        field not in previous_record
                        or not values_equal(previous_record[field], value)
                    ):
                        metrics["changed_host_field_count"] += 1
                        record_changed = True

                # Count each evidence-group key supplied after the initial
                # observation separately from whether its content changed.
                for field in metrics["field_post_initial_supplied_counts"]:
                    if field not in incoming:
                        continue

                    metrics["field_post_initial_supplied_counts"][field] += 1

                    if field not in previous_record:
                        metrics["field_post_initial_newly_observed_counts"][field] += 1
                    elif values_equal(previous_record[field], incoming[field]):
                        metrics["field_post_initial_value_unchanged_counts"][field] += 1
                    else:
                        metrics["field_post_initial_value_changed_counts"][field] += 1

                if record_changed:
                    metrics["host_records_with_changed_fields"] += 1

                empty_fields = collect_empty_list_fields(incoming)
                metrics["empty_list_field_count"] += len(empty_fields)

            if not torch.equal(previous_features, features.detach().cpu()):
                metrics["feature_change_observation_count"] += 1

        # Ensure five local observations form the expected global state.
        global_state = runner.get_global_state(next_observations)

        if global_state.shape != (GLOBAL_STATE_SIZE,):
            raise ValueError(
                f"Global state shape was {tuple(global_state.shape)}, "
                f"expected ({GLOBAL_STATE_SIZE},)"
            )

        if not torch.isfinite(global_state).all():
            raise ValueError("Global critic state contains non-finite values")

        observations = next_observations
        steps_completed += 1

        if terminated:
            break

    final_metrics = {}

    for agent in agent_names:
        status = runner.observation_memory.status(agent)
        metrics = agent_metrics[agent]
        ages = list(status["host_age_steps"].values())

        final_metrics[agent] = {
            **metrics,
            "final_known_hosts": status["known_host_count"],
            "final_nonzero_features": int(
                torch.count_nonzero(observations[agent]).item()
            ),
            "max_host_age_steps": max(ages, default=None),
            "mean_host_age_steps": (
                float(np.mean(ages)) if ages else None
            ),
            "final_host_age_summary": summarize_host_ages(
                status["host_age_steps"]
            ),
            "final_field_age_summary": summarize_field_ages(
                status["host_field_age_steps"],
                status["host_unobserved_fields"],
                sorted(runner.observation_memory.host_record_keys),
            ),
            "final_unobserved_field_counts": {
                field_name: sum(
                    field_name in fields
                    for fields in status["host_unobserved_fields"].values()
                )
                for field_name in sorted(
                    runner.observation_memory.host_record_keys
                )
            },
            "freshness_by_observation_step": (
                metrics["freshness_by_observation_step"]
            ),
            "known_host_reobservations": metrics["known_host_reobservations"],
            "aged_host_refresh_count": metrics["aged_host_refresh_count"],
            "observation_step": status["observation_step"],
            "raw_observation_count": status["raw_observation_count"],
            "host_update_count": status["host_update_count"],
        }

    return {
        "seed": seed,
        "steps_completed": steps_completed,
        "terminated": bool(terminated),
        "truncated_by_audit_limit": (
            steps_completed == MAX_AUDIT_STEPS and not terminated
        ),
        "agents": final_metrics,
    }


def main():
    print("=" * 72)
    print("SAGE-DEFENCE MULTI-SEED OBSERVATION-MEMORY AUDIT")
    print("=" * 72)
    print("Seeds:", SEEDS)
    print("Maximum steps per seed:", MAX_AUDIT_STEPS)
    print("Action selection: deterministic")
    print("Training updates: DISABLED")
    print("Checkpoint writes: DISABLED")
    print()

    agent_names = CAGE4MAPPOEnvironmentRunner.AGENT_NAMES

    actors, critic, trainer, models, original_parameters, checkpoint_meta = (
        load_models_and_trainer(agent_names)
    )

    seed_results = []

    for seed in SEEDS:
        print(f"Running seed {seed} ...")

        result = audit_one_seed(
            seed=seed,
            actors=actors,
            trainer=trainer,
        )

        seed_results.append(result)

        print(
            f"  steps={result['steps_completed']}, "
            f"terminated={result['terminated']}"
        )

        for agent, metrics in result["agents"].items():
            print(
                f"  {agent}: hosts={metrics['initial_known_hosts']} -> "
                f"{metrics['final_known_hosts']}, "
                f"records={metrics['host_records_processed']}, "
                f"changed_fields={metrics['changed_host_field_count']}, "
                f"empty_lists={metrics['empty_list_field_count']}, "
                f"max_age={metrics['max_host_age_steps']}"
            )

    unchanged = parameters_unchanged(
        models,
        original_parameters,
    )

    if not unchanged:
        raise RuntimeError(
            "Model parameters changed during a read-only audit."
        )

    report = {
        "audit_name": "multi_seed_observation_memory_audit",
        "created_at": datetime.now().astimezone().isoformat(),
        "configuration": {
            **checkpoint_meta,
            "seeds": SEEDS,
            "max_steps_per_seed": MAX_AUDIT_STEPS,
            "environment_steps": ENVIRONMENT_STEPS,
            "observation_size": OBSERVATION_SIZE,
            "global_state_size": GLOBAL_STATE_SIZE,
            "action_size": ACTION_SIZE,
            "freshness_age_bands": {
                "age_0": 0,
                "age_1_2": "1-2",
                "age_3_5": "3-5",
                "age_6_10": "6-10",
                "age_11_plus": "11+",
            },
            "freshness_thresholds_are_descriptive_only": True,
            "field_level_freshness_diagnostic_only": True,
            "unobserved_fields_are_not_assigned_age_zero": True,
            "ttl_enforced": False,
            "freshness_changes_policy_actions": False,
            "field_refresh_counts_are_separate_from_content_change_counts": True,
            "field_refresh_counts_exclude_initial_observation": True,
            "deterministic_actions": True,
            "training_performed": False,
            "checkpoint_modified": False,
            "model_parameters_unchanged": unchanged,
        },
        "results": seed_results,
        "interpretation_note": (
            "This is an observation-memory behavior audit using a legacy "
            "episode-20 checkpoint only to drive deterministic actions. "
            "It is not a corrected-policy performance evaluation. Host-age "
            "bands and field-level ages are descriptive only; fields that "
            "have never been observed are reported separately rather than "
            "assigned age zero. No host TTL, deletion, action "
            "restriction, or model-input change is applied."
        ),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = OUTPUT_DIR / (
        f"observation_memory_multiseed_audit_{timestamp}.json"
    )

    with output_path.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print()
    print("=" * 72)
    print("AUDIT COMPLETED")
    print("=" * 72)
    print("Model parameters unchanged:", unchanged)
    print("Checkpoint modified: False")
    print("Training performed: False")
    print("Report saved:", output_path.resolve())


if __name__ == "__main__":
    main()
