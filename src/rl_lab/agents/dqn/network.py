from __future__ import annotations

import torch
from torch import nn


class MLPQNetwork(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden_sizes: list[int]):
        super().__init__()
        layers: list[nn.Module] = []
        input_dim = obs_dim
        for hidden in hidden_sizes:
            layers.extend([nn.Linear(input_dim, hidden), nn.ReLU()])
            input_dim = hidden
        layers.append(nn.Linear(input_dim, action_dim))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
