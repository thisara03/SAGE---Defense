
import torch


class RolloutBuffer:

    def __init__(self):

        self.clear()

    def clear(self):

        self.observations = []
        self.global_states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.dones = []
        self.action_masks = []

    def add(
        self,
        observation,
        global_state,
        action,
        log_prob,
        reward,
        done,
        action_mask
    ):

        self.observations.append(
            torch.as_tensor(observation, dtype=torch.float32).detach().clone()
        )

        self.global_states.append(
            torch.as_tensor(global_state, dtype=torch.float32).detach().clone()
        )

        self.actions.append(
            torch.as_tensor(action, dtype=torch.long).detach().clone()
        )

        self.log_probs.append(
            torch.as_tensor(log_prob, dtype=torch.float32).detach().clone()
        )

        self.rewards.append(float(reward))

        self.dones.append(float(done))

        self.action_masks.append(
            torch.as_tensor(action_mask, dtype=torch.bool).detach().clone()
        )

    def get_batch(self, device="cpu"):

        if len(self.rewards) == 0:
            raise ValueError("Rollout buffer is empty")

        return {
            "observations": torch.stack(self.observations).to(device),
            "global_states": torch.stack(self.global_states).to(device),
            "actions": torch.stack(self.actions).to(device),
            "log_probs": torch.stack(self.log_probs).to(device),
            "rewards": torch.tensor(
                self.rewards,
                dtype=torch.float32,
                device=device
            ),
            "dones": torch.tensor(
                self.dones,
                dtype=torch.float32,
                device=device
            ),
            "action_masks": torch.stack(self.action_masks).to(device)
        }

    def __len__(self):

        return len(self.rewards)
