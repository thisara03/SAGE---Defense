import torch
import torch.nn as nn
from torch.distributions import Categorical


class ActorNetwork(nn.Module):

    def __init__(self, observation_size, action_size, hidden_size=128):
        super().__init__()

        self.action_size = action_size

        self.network = nn.Sequential(
            nn.Linear(observation_size, hidden_size),
            nn.ReLU(),

            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),

            nn.Linear(hidden_size, action_size)
        )

    def forward(self, observation, action_mask=None):

        # Generate raw action logits
        logits = self.network(observation)

        # Apply valid-action mask
        if action_mask is not None:

            action_mask = torch.as_tensor(
                action_mask,
                dtype=torch.bool,
                device=logits.device
            )

            if action_mask.shape != logits.shape:
                raise ValueError(
                    "Action mask shape must match actor output shape"
                )

            if not torch.all(action_mask.any(dim=-1)):
                raise ValueError(
                    "At least one action must be valid"
                )

            logits = logits.masked_fill(
                ~action_mask,
                torch.finfo(logits.dtype).min
            )

        return logits

    def get_action(self, observation, action_mask=None, deterministic=False):

        logits = self.forward(observation, action_mask)

        # Convert logits into a probability distribution
        distribution = Categorical(logits=logits)

        if deterministic:
            action = torch.argmax(logits, dim=-1)
        else:
            action = distribution.sample()

        log_probability = distribution.log_prob(action)

        return action, log_probability, distribution.probs