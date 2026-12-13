"""Decision-aware and environment-time rollout buffers for SAGE-Defence V2."""

from copy import deepcopy

import torch


class DecisionRolloutBuffer:
    """Stores completed (or time-limit-censored) decisions for one agent.

    Rewards are already accumulated and discounted over the decision's
    environment-time duration by the environment runner.
    """

    def __init__(self, agent_name):
        if not isinstance(agent_name, str) or not agent_name.strip():
            raise ValueError("agent_name must be a non-empty string")
        self.agent_name = agent_name
        self.transitions = []

    def clear(self):
        self.transitions.clear()

    def add(
        self,
        observation,
        global_state,
        action,
        log_prob,
        action_mask,
        reward,
        duration,
        next_observation,
        next_global_state,
        done,
        truncated=False,
        action_probs=None,
        accepted=True,
        executed=True,
        execution_status="EXECUTED",
        undiscounted_reward=None,
        start_step=None,
        end_step=None,
    ):
        if not accepted:
            raise ValueError("Only accepted policy decisions may enter the buffer")
        if isinstance(duration, bool) or not isinstance(duration, int) or duration <= 0:
            raise ValueError("duration must be a positive integer")
        if not isinstance(done, bool) or not isinstance(truncated, bool):
            raise TypeError("done and truncated must be booleans")
        if done and truncated:
            raise ValueError("A transition cannot be both terminal and truncated")

        obs = torch.as_tensor(observation, dtype=torch.float32).detach().clone().reshape(-1)
        state = torch.as_tensor(global_state, dtype=torch.float32).detach().clone().reshape(-1)
        next_obs = torch.as_tensor(next_observation, dtype=torch.float32).detach().clone().reshape(-1)
        next_state = torch.as_tensor(next_global_state, dtype=torch.float32).detach().clone().reshape(-1)
        mask = torch.as_tensor(action_mask, dtype=torch.bool).detach().clone().reshape(-1)

        action = int(action)
        if mask.numel() == 0 or not bool(mask.any()):
            raise ValueError("action_mask must contain at least one valid action")
        if action < 0 or action >= mask.numel():
            raise ValueError("action index is outside the action mask")
        if not bool(mask[action]):
            raise ValueError("selected action is not valid under action_mask")

        probs = None
        if action_probs is not None:
            probs = torch.as_tensor(action_probs, dtype=torch.float32).detach().clone().reshape(-1)
            if probs.numel() != mask.numel():
                raise ValueError("action_probs and action_mask must have equal lengths")

        transition = {
            "agent_name": self.agent_name,
            "observation": obs,
            "global_state": state,
            "action": action,
            "log_prob": float(torch.as_tensor(log_prob).detach().cpu().item()),
            "action_mask": mask,
            "action_probs": probs,
            "reward": float(reward),
            "undiscounted_reward": (
                float(reward) if undiscounted_reward is None
                else float(undiscounted_reward)
            ),
            "duration": duration,
            "next_observation": next_obs,
            "next_global_state": next_state,
            "done": done,
            "truncated": truncated,
            "accepted": True,
            "executed": bool(executed),
            "execution_status": str(execution_status),
            "start_step": start_step,
            "end_step": end_step,
        }
        self.transitions.append(transition)
        return transition

    def get_batch(self):
        """Return independent copies of stored transition records."""
        return [
            {
                key: (value.detach().clone() if torch.is_tensor(value) else deepcopy(value))
                for key, value in transition.items()
            }
            for transition in self.transitions
        ]

    def __len__(self):
        return len(self.transitions)


class EnvironmentStepBuffer:
    """Stores one synchronized centralized-critic record per CybORG step."""

    def __init__(self):
        self.steps = []

    def clear(self):
        self.steps.clear()

    def add(self, global_state, reward, next_global_state, done, step_index=None):
        if not isinstance(done, bool):
            raise TypeError("done must be a boolean")

        state = torch.as_tensor(global_state, dtype=torch.float32).detach().clone().reshape(-1)
        next_state = torch.as_tensor(next_global_state, dtype=torch.float32).detach().clone().reshape(-1)
        if state.numel() != next_state.numel():
            raise ValueError("global_state and next_global_state sizes must match")

        record = {
            "global_state": state,
            "reward": float(reward),
            "next_global_state": next_state,
            "done": done,
            "step_index": step_index,
        }
        self.steps.append(record)
        return record

    def get_batch(self, device="cpu"):
        if not self.steps:
            raise ValueError("Environment-step buffer is empty")
        return {
            "global_states": torch.stack([item["global_state"] for item in self.steps]).to(device),
            "rewards": torch.tensor(
                [item["reward"] for item in self.steps], dtype=torch.float32, device=device
            ),
            "next_global_states": torch.stack(
                [item["next_global_state"] for item in self.steps]
            ).to(device),
            "dones": torch.tensor(
                [item["done"] for item in self.steps], dtype=torch.float32, device=device
            ),
        }

    def __len__(self):
        return len(self.steps)