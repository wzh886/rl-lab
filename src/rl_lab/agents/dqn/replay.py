from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass(slots=True)
class ReplayBatch:
    observations: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    next_observations: torch.Tensor
    dones: torch.Tensor


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, device: torch.device):
        self.capacity = capacity
        self.device = device
        self._ptr = 0
        self._size = 0
        self._obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self._actions = np.zeros((capacity,), dtype=np.int64)
        self._rewards = np.zeros((capacity,), dtype=np.float32)
        self._dones = np.zeros((capacity,), dtype=np.float32)

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        done: bool,
    ) -> None:
        idx = self._ptr
        self._obs[idx] = observation
        self._actions[idx] = action
        self._rewards[idx] = reward
        self._next_obs[idx] = next_observation
        self._dones[idx] = float(done)

        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(self, batch_size: int) -> ReplayBatch:
        indices = np.random.randint(0, self._size, size=batch_size)
        return ReplayBatch(
            observations=torch.as_tensor(self._obs[indices], device=self.device),
            actions=torch.as_tensor(self._actions[indices], device=self.device).long(),
            rewards=torch.as_tensor(self._rewards[indices], device=self.device),
            next_observations=torch.as_tensor(self._next_obs[indices], device=self.device),
            dones=torch.as_tensor(self._dones[indices], device=self.device),
        )
