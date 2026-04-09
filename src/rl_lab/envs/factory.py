from __future__ import annotations

from rl_lab.config import EnvConfig
from rl_lab.envs.gym_env import GymEnvAdapter


def make_env(config: EnvConfig) -> GymEnvAdapter:
    return GymEnvAdapter(
        env_id=config.id,
        render_mode=config.render_mode,
        max_episode_steps=config.max_episode_steps,
    )
