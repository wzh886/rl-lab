from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box, Discrete

from rl_lab.envs.base import StepResult


class GymEnvAdapter:
    def __init__(self, env_id: str, render_mode: str | None = None, max_episode_steps: int | None = None):
        self._env = gym.make(env_id, render_mode=render_mode)
        if max_episode_steps is not None:
            self._env = gym.wrappers.TimeLimit(self._env.unwrapped, max_episode_steps=max_episode_steps)

        if not isinstance(self._env.observation_space, Box):
            raise TypeError("This starter currently supports continuous Box observations.")
        if not isinstance(self._env.action_space, Discrete):
            raise TypeError("This starter currently supports discrete action spaces for DQN.")

        self._obs_dim = int(np.prod(self._env.observation_space.shape))
        self._action_dim = int(self._env.action_space.n)

    @property
    def obs_dim(self) -> int:
        return self._obs_dim

    @property
    def action_dim(self) -> int:
        return self._action_dim

    def reset(self, seed: int | None = None) -> np.ndarray:
        obs, _ = self._env.reset(seed=seed)
        return np.asarray(obs, dtype=np.float32).reshape(-1)

    def step(self, action: int) -> StepResult:
        obs, reward, terminated, truncated, info = self._env.step(action)
        return StepResult(
            observation=np.asarray(obs, dtype=np.float32).reshape(-1),
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
            info=dict(info),
        )

    def sample_action(self) -> int:
        return int(self._env.action_space.sample())

    def close(self) -> None:
        self._env.close()
