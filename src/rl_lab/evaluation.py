from __future__ import annotations

import statistics

import numpy as np

from rl_lab.agents.dqn.agent import DQNAgent
from rl_lab.envs.base import EnvAdapter


def evaluate_policy(env: EnvAdapter, agent: DQNAgent, episodes: int, seed: int) -> dict[str, float]:
    returns: list[float] = []
    lengths: list[int] = []

    for episode_idx in range(episodes):
        observation = env.reset(seed=seed + episode_idx)
        done = False
        episode_return = 0.0
        steps = 0
        while not done:
            action = agent.act(observation, epsilon=0.0)
            result = env.step(action)
            observation = result.observation
            episode_return += result.reward
            steps += 1
            done = result.terminated or result.truncated
        returns.append(episode_return)
        lengths.append(steps)

    return {
        "return_mean": float(np.mean(returns)),
        "return_std": float(np.std(returns)),
        "return_median": float(statistics.median(returns)),
        "episode_length_mean": float(np.mean(lengths)),
    }
