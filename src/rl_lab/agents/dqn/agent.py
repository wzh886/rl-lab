from __future__ import annotations

from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim

from rl_lab.config import DQNConfig, NetworkConfig
from rl_lab.agents.dqn.network import MLPQNetwork
from rl_lab.agents.dqn.replay import ReplayBuffer


class DQNAgent:
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        config: DQNConfig,
        network_config: NetworkConfig,
        device: torch.device,
    ):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.config = config
        self.device = device

        self.q_network = MLPQNetwork(obs_dim, action_dim, network_config.hidden_sizes).to(device)
        self.target_network = MLPQNetwork(obs_dim, action_dim, network_config.hidden_sizes).to(device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=config.learning_rate)
        self.replay_buffer = ReplayBuffer(config.buffer_size, obs_dim, device)
        self._loss: float | None = None

    def act(self, observation: np.ndarray, epsilon: float = 0.0) -> int:
        if np.random.random() < epsilon:
            return int(np.random.randint(self.action_dim))

        obs_tensor = torch.as_tensor(observation, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.q_network(obs_tensor)
        return int(torch.argmax(q_values, dim=1).item())

    def observe(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        done: bool,
    ) -> None:
        self.replay_buffer.add(observation, action, reward, next_observation, done)

    def maybe_learn(self, global_step: int) -> dict[str, float]:
        if global_step < self.config.learning_starts:
            return {}
        if len(self.replay_buffer) < self.config.batch_size:
            return {}
        if global_step % self.config.train_frequency != 0:
            return {}

        batch = self.replay_buffer.sample(self.config.batch_size)
        q_values = self.q_network(batch.observations)
        chosen_q = q_values.gather(1, batch.actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            if self.config.double_dqn:
                next_actions = self.q_network(batch.next_observations).argmax(dim=1, keepdim=True)
                next_q = self.target_network(batch.next_observations).gather(1, next_actions).squeeze(1)
            else:
                next_q = self.target_network(batch.next_observations).max(dim=1).values
            targets = batch.rewards + (1.0 - batch.dones) * self.config.gamma * next_q

        loss = F.mse_loss(chosen_q, targets)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_network.parameters(), self.config.gradient_clip_norm)
        self.optimizer.step()
        self._loss = float(loss.item())

        if global_step % self.config.target_update_interval == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        return {"loss": self._loss}

    def state_dict(self) -> dict:
        return {
            "q_network": self.q_network.state_dict(),
            "target_network": self.target_network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "config": asdict(self.config),
            "obs_dim": self.obs_dim,
            "action_dim": self.action_dim,
        }

    def load_state_dict(self, state: dict) -> None:
        self.q_network.load_state_dict(state["q_network"])
        self.target_network.load_state_dict(state["target_network"])
        self.optimizer.load_state_dict(state["optimizer"])
