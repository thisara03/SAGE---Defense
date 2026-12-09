
import torch
import torch.nn as nn


class CentralCritic(nn.Module):

    def __init__(self, state_size, hidden_size=128):
        super().__init__()

        self.state_size = state_size

        self.network = nn.Sequential(

            nn.Linear(state_size, hidden_size),
            nn.ReLU(),

            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),

            nn.Linear(hidden_size, 1)
        )

    def forward(self, global_state):

        if global_state.shape[-1] != self.state_size:
            raise ValueError(
                f"Expected state size {self.state_size}, "
                f"received {global_state.shape[-1]}"
            )

        value = self.network(global_state)

        return value
