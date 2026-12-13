"""Decision-aware asynchronous CybORG runner for SAGE-Defence V2.

This runner is deliberately separate from the recovered/original runner.
It uses only public CybORG interfaces plus the controller's observed
``actions_in_progress`` state to avoid submitting new policy actions for busy
agents. Candidate action identity is checked after each step to distinguish
accepted/executed actions from actions replaced by CybORG validation.
"""

from copy import deepcopy

import numpy as np
import torch

from continual_learning.drift_detector import ConceptDriftDetector
from environment.action_decoder import ActionDecoder
from environment.observation_adapter import ObservationAdapter
from environment.observation_memory import ObservationMemory
from mappo.rollout_buffer_v2 import DecisionRolloutBuffer, EnvironmentStepBuffer


class CAGE4MAPPOEnvironmentRunnerV2:
    AGENT_NAMES = (
        "blue_agent_0",
        "blue_agent_1",
        "blue_agent_2",
        "blue_agent_3",
        "blue_agent_4",
    )

    # Preserve the original actor/checkpoint action-index ordering.
    ACTION_NAMES = (
        "SLEEP",
        "ANALYSE",
        "REMOVE",
        "RESTORE",
        "DEPLOY_DECOY",
        "BLOCK_TRAFFIC",
        "ALLOW_TRAFFIC",
        "MONITOR",
    )

    # These are the actions enabled by the recovered runner's original mask.
    INITIAL_ACTIONS = frozenset({"ANALYSE", "SLEEP", "MONITOR"})

    def __init__(
        self,
        cyborg,
        actors,
        trainer=None,
        max_steps=100,
        device="cpu",
        continual_learning_manager=None,
        drift_detector=None,
    ):
        if set(actors) != set(self.AGENT_NAMES):
            raise ValueError("actors must contain exactly the five Blue agent names")
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps <= 0:
            raise ValueError("max_steps must be a positive integer")

        self.cyborg = cyborg
        self.actors = actors
        self.trainer = trainer
        self.max_steps = max_steps
        self.device = torch.device(device)
        self.continual_learning_manager = continual_learning_manager
        self.drift_detector = drift_detector or ConceptDriftDetector()

        self.observation_adapter = ObservationAdapter()
        self.action_decoder = ActionDecoder()
        self.observation_memory = ObservationMemory(
            agent_names=self.AGENT_NAMES,
            adapter=self.observation_adapter,
        )

        self.buffers = {
            agent: DecisionRolloutBuffer(agent)
            for agent in self.AGENT_NAMES
        }
        self.environment_buffer = EnvironmentStepBuffer()
        self.pending_decisions = {}
        self.drift_stream_id = "blue_team_episode_reward"
        self.last_execution_statistics = {}

        # The current actor interface uses 16 local features and 8 action logits.
        for agent, actor in self.actors.items():
            if getattr(actor, "action_size", None) != len(self.ACTION_NAMES):
                raise ValueError(f"{agent} actor must have {len(self.ACTION_NAMES)} actions")

    def reset_buffers(self):
        for buffer in self.buffers.values():
            buffer.clear()
        self.environment_buffer.clear()
        self.pending_decisions.clear()

    def get_agent_observation(self, agent_name):
        raw_observation = self.cyborg.get_observation(agent_name)
        features = self.observation_memory.update(agent_name, raw_observation)
        return torch.as_tensor(
            features, dtype=torch.float32, device=self.device
        )

    def get_global_state(self, observations):
        return torch.cat(
            [observations[agent] for agent in self.AGENT_NAMES], dim=0
        )

    def is_agent_available(self, agent_name):
        """Return True only when CybORG and this runner have no active decision."""
        if agent_name in self.pending_decisions:
            return False
        controller = self.cyborg.environment_controller
        active = controller.actions_in_progress.get(agent_name)
        return active is None

    def get_valid_actions(self, agent_name):
        action_space = self.cyborg.get_action_space(agent_name)
        observation = self.cyborg.get_observation(agent_name)
        valid_actions = {}
        mask = []

        for action_name in self.ACTION_NAMES:
            if action_name not in self.INITIAL_ACTIONS:
                mask.append(False)
                continue

            action_object, decoded_name = self.action_decoder.decode(
                action_name, observation, action_space
            )
            is_valid = decoded_name == action_name
            mask.append(is_valid)
            if is_valid:
                valid_actions[action_name] = action_object

        if not mask or not mask[0]:
            raise RuntimeError(f"SLEEP is unavailable for {agent_name}")

        action_mask = torch.tensor(
            mask, dtype=torch.bool, device=self.device
        )
        return action_mask, valid_actions

    def select_actions(self, observations, deterministic=False):
        """Select actions only for currently eligible agents."""
        actions = {}
        selected_indices = {}

        for agent_name in self.AGENT_NAMES:
            if not self.is_agent_available(agent_name):
                continue

            observation = observations[agent_name]
            action_mask, valid_actions = self.get_valid_actions(agent_name)

            with torch.no_grad():
                action, log_prob, action_probs = self.actors[agent_name].get_action(
                    observation.unsqueeze(0),
                    action_mask.unsqueeze(0),
                    deterministic=deterministic,
                )

            action_index = int(action.item())
            action_name = self.ACTION_NAMES[action_index]
            if action_name not in valid_actions:
                raise RuntimeError(
                    f"Selected action {action_name} was not validated for {agent_name}"
                )

            action_object = valid_actions[action_name]
            actions[agent_name] = action_object
            selected_indices[agent_name] = {
                "action": action_index,
                "log_prob": log_prob.squeeze(0).detach().clone(),
                "action_mask": action_mask.detach().clone(),
                "action_probs": action_probs.squeeze(0).detach().clone(),
                "action_name": action_name,
                "action_object": action_object,
            }

        return actions, selected_indices

    def _action_status(self, agent_name, action_object):
        """Inspect whether this exact submitted object is pending or executed."""
        controller = self.cyborg.environment_controller
        pending = controller.actions_in_progress.get(agent_name)
        if pending is not None and pending.get("action") is action_object:
            return "IN_PROGRESS"

        scheduled = controller.action.get(agent_name, [])
        if not isinstance(scheduled, (list, tuple)):
            scheduled = [scheduled]
        if any(item is action_object for item in scheduled):
            return "EXECUTED"
        return "NOT_CONFIRMED"

    def extract_team_reward(self, rewards):
        if isinstance(rewards, (int, float, np.number)):
            return float(rewards)
        if not isinstance(rewards, dict):
            raise TypeError(f"Unsupported reward format: {type(rewards)}")

        blue_rewards = []
        for agent in self.AGENT_NAMES:
            agent_rewards = rewards.get(agent, {})
            if not isinstance(agent_rewards, dict):
                continue
            benchmark_reward = agent_rewards.get("BlueRewardMachine", 0)
            action_cost = agent_rewards.get("action_cost", 0)
            blue_rewards.append(float(benchmark_reward) + float(action_cost))

        return float(np.mean(blue_rewards)) if blue_rewards else 0.0

    def check_episode_done(self, dones):
        if isinstance(dones, (bool, np.bool_)):
            return bool(dones)
        if not isinstance(dones, dict):
            return False
        if "__all__" in dones:
            return bool(dones["__all__"])
        return all(bool(dones.get(agent, False)) for agent in self.AGENT_NAMES)

    @staticmethod
    def tensor_to_numpy(tensor):
        return tensor.detach().cpu().numpy().copy()

    def _start_decision(self, agent_name, observation, global_state, selected, step_index):
        action_object = selected["action_object"]
        status = self._action_status(agent_name, action_object)
        if status == "NOT_CONFIRMED":
            return False

        self.pending_decisions[agent_name] = {
            "agent_name": agent_name,
            "observation": observation.detach().clone(),
            "global_state": global_state.detach().clone(),
            "selected": selected,
            "action_object": action_object,
            "discounted_reward": 0.0,
            "undiscounted_reward": 0.0,
            "duration": 0,
            "start_step": step_index,
        }
        return True

    def _finish_decision(
        self,
        agent_name,
        next_observation,
        next_global_state,
        done,
        truncated,
        executed,
        execution_status,
        end_step,
    ):
        pending = self.pending_decisions.pop(agent_name)
        selected = pending["selected"]
        self.buffers[agent_name].add(
            observation=pending["observation"],
            global_state=pending["global_state"],
            action=selected["action"],
            log_prob=selected["log_prob"],
            action_mask=selected["action_mask"],
            action_probs=selected["action_probs"],
            reward=pending["discounted_reward"],
            undiscounted_reward=pending["undiscounted_reward"],
            duration=pending["duration"],
            next_observation=next_observation,
            next_global_state=next_global_state,
            done=bool(done),
            truncated=bool(truncated),
            accepted=True,
            executed=bool(executed),
            execution_status=execution_status,
            start_step=pending["start_step"],
            end_step=end_step,
        )

        # Historical rehearsal should contain confirmed completed actions only.
        if executed:
            self.store_experience(agent_name, self.buffers[agent_name].transitions[-1])

    def store_experience(self, agent_name, transition):
        if self.continual_learning_manager is None:
            return
        experience = {
            "agent_name": agent_name,
            "observation": self.tensor_to_numpy(transition["observation"]),
            "global_state": self.tensor_to_numpy(transition["global_state"]),
            "action": int(transition["action"]),
            "action_mask": self.tensor_to_numpy(transition["action_mask"]),
            "action_probs": (
                self.tensor_to_numpy(transition["action_probs"])
                if transition["action_probs"] is not None else None
            ),
            "log_prob": float(transition["log_prob"]),
            "reward": float(transition["reward"]),
            "next_observation": self.tensor_to_numpy(transition["next_observation"]),
            "next_global_state": self.tensor_to_numpy(transition["next_global_state"]),
            "done": bool(transition["done"]),
            "duration": int(transition["duration"]),
            "accepted": True,
            "executed": True,
            "execution_status": transition["execution_status"],
        }
        self.continual_learning_manager.add_experience(experience)

    def detect_episode_drift(self, episode_reward, episode_steps):
        if episode_steps <= 0:
            raise ValueError("episode_steps must be positive")
        average_reward = float(episode_reward) / float(episode_steps)
        result = self.drift_detector.update(
            stream_id=self.drift_stream_id,
            value=average_reward,
        )
        return {
            "metric": "average_team_reward_per_step",
            "observed_value": average_reward,
            "drift_detected": result["drift_detected"],
            "drift_event": result["drift_event"],
            "observation_count": result["observation_count"],
        }

    def process_drift_event(self, drift_result):
        if not drift_result["drift_detected"]:
            return {
                "adaptation_triggered": False,
                "reason": "No concept drift detected",
                "adaptation_request": None,
                "consolidated_experiences": 0,
            }
        if self.continual_learning_manager is None:
            return {
                "adaptation_triggered": False,
                "reason": "Continual Learning Manager is not configured",
                "adaptation_request": None,
                "consolidated_experiences": 0,
            }

        drift_event = drift_result.get("drift_event")
        if drift_event is None:
            raise RuntimeError("Drift detected but no drift event was returned")

        manager_result = self.continual_learning_manager.handle_drift_event(drift_event)
        if not manager_result["accepted"]:
            return {
                "adaptation_triggered": False,
                "reason": manager_result["reason"],
                "adaptation_request": None,
                "consolidated_experiences": 0,
            }

        consolidated = self.continual_learning_manager.consolidate_experiences()
        return {
            "adaptation_triggered": True,
            "reason": "Drift event registered; adaptation review required",
            "adaptation_request": manager_result["adaptation_request"],
            "consolidated_experiences": consolidated,
        }

    def run_historical_rehearsal(self, batch_size=32, rehearsal_coef=0.01):
        if self.continual_learning_manager is None:
            raise RuntimeError("Continual Learning Manager is not configured")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if not np.isfinite(rehearsal_coef) or rehearsal_coef <= 0:
            raise ValueError("rehearsal_coef must be positive and finite")

        results = {}
        for agent_name in self.AGENT_NAMES:
            historical = self.continual_learning_manager.sample_historical_agent_batch(
                agent_name=agent_name, batch_size=batch_size
            )
            if not historical:
                results[agent_name] = {
                    "status": "SKIPPED",
                    "reason": "No historical experiences available",
                    "samples_used": 0,
                }
                continue
            if self.trainer is None:
                raise RuntimeError("A trainer is required for historical rehearsal")
            metrics = self.trainer.rehearse(
                agent_name=agent_name,
                experiences=historical,
                rehearsal_coef=rehearsal_coef,
            )
            results[agent_name] = {"status": "COMPLETED", **metrics}

        return {
            "rehearsal_results": results,
            "agents_rehearsed": sum(
                1 for item in results.values() if item["status"] == "COMPLETED"
            ),
            "total_samples_used": sum(
                item.get("samples_used", 0) for item in results.values()
            ),
        }

    def run_episode(self, seed=None, update_policy=False, deterministic=False):
        """Run one episode and collect asynchronous accepted decisions.

        By default this is collection/evaluation only. Pass update_policy=True
        only after explicitly configuring this runner with MAPPOTrainerV2.
        """
        self.reset_buffers()
        self.observation_memory.reset()
        self.cyborg.reset(seed=seed)

        observations = {
            agent: self.get_agent_observation(agent)
            for agent in self.AGENT_NAMES
        }

        episode_reward = 0.0
        episode_steps = 0
        episode_done = False
        truncated = False
        stats = {
            agent: {
                "submitted": 0,
                "accepted": 0,
                "rejected_or_unconfirmed": 0,
                "completed": 0,
                "truncated_in_progress": 0,
            }
            for agent in self.AGENT_NAMES
        }

        for step_index in range(self.max_steps):
            global_state = self.get_global_state(observations)
            actions, selected = self.select_actions(
                observations, deterministic=deterministic
            )
            for agent in selected:
                stats[agent]["submitted"] += 1

            next_raw, rewards, dones, infos = self.cyborg.parallel_step(actions)
            team_reward = self.extract_team_reward(rewards)
            episode_reward += team_reward
            episode_done = self.check_episode_done(dones)
            truncated = (step_index == self.max_steps - 1) and not episode_done

            next_observations = {
                agent: self.get_agent_observation(agent)
                for agent in self.AGENT_NAMES
            }
            next_global_state = self.get_global_state(next_observations)
            self.environment_buffer.add(
                global_state=global_state,
                reward=team_reward,
                next_global_state=next_global_state,
                done=episode_done,
                step_index=step_index,
            )

            # Register newly submitted decisions only after CybORG confirms
            # either the exact action is pending or that exact object executed.
            for agent_name, selected_action in selected.items():
                accepted = self._start_decision(
                    agent_name,
                    observations[agent_name],
                    global_state,
                    selected_action,
                    step_index,
                )
                if accepted:
                    stats[agent_name]["accepted"] += 1
                else:
                    stats[agent_name]["rejected_or_unconfirmed"] += 1

            # Allocate each environment-step reward to every currently active
            # decision, using the within-decision discount exponent.
            gamma = getattr(self.trainer, "gamma", 0.99)
            for pending in self.pending_decisions.values():
                pending["discounted_reward"] += (gamma ** pending["duration"]) * team_reward
                pending["undiscounted_reward"] += team_reward
                pending["duration"] += 1

            # Close decisions only when the exact submitted action is observed
            # in the controller's scheduled/executed action list.
            for agent_name in list(self.pending_decisions):
                pending = self.pending_decisions[agent_name]
                status = self._action_status(agent_name, pending["action_object"])
                if status == "EXECUTED":
                    self._finish_decision(
                        agent_name,
                        next_observations[agent_name],
                        next_global_state,
                        episode_done,
                        False,
                        True,
                        "EXECUTED",
                        step_index,
                    )
                    stats[agent_name]["completed"] += 1

            observations = next_observations
            episode_steps += 1
            if episode_done or truncated:
                break

        # Preserve accepted actions still running at the episode horizon.
        # These are censored transitions: actor learning can bootstrap from
        # the final state, but they are not copied into historical replay.
        if self.pending_decisions:
            final_global_state = self.get_global_state(observations)
            for agent_name in list(self.pending_decisions):
                self._finish_decision(
                    agent_name,
                    observations[agent_name],
                    final_global_state,
                    episode_done,
                    truncated and not episode_done,
                    False,
                    "IN_PROGRESS_AT_EPISODE_END",
                    episode_steps - 1,
                )
                stats[agent_name]["truncated_in_progress"] += 1

        training_metrics = None
        if update_policy:
            if self.trainer is None or not hasattr(self.trainer, "update"):
                raise RuntimeError("MAPPOTrainerV2 must be configured before policy updates")
            training_metrics = self.trainer.update(
                self.buffers, self.environment_buffer
            )

        drift_result = self.detect_episode_drift(episode_reward, episode_steps)
        adaptation_result = self.process_drift_event(drift_result)
        replay_statistics = (
            self.continual_learning_manager.get_replay_statistics()
            if self.continual_learning_manager is not None else None
        )

        self.last_execution_statistics = deepcopy(stats)
        return {
            "episode_reward": float(episode_reward),
            "episode_steps": episode_steps,
            "episode_done": bool(episode_done),
            "truncated": bool(truncated),
            "average_team_reward_per_step": (
                float(episode_reward / episode_steps) if episode_steps else 0.0
            ),
            "training_metrics": training_metrics,
            "drift_detection": drift_result,
            "adaptation": adaptation_result,
            "replay_statistics": replay_statistics,
            "decision_counts": {
                agent: len(self.buffers[agent]) for agent in self.AGENT_NAMES
            },
            "execution_statistics": stats,
            "environment_steps_recorded": len(self.environment_buffer),
        }