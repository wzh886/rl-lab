from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class EnvConfig:
    id: str
    render_mode: str | None = None
    max_episode_steps: int | None = None


@dataclass(slots=True)
class NetworkConfig:
    hidden_sizes: list[int] = field(default_factory=lambda: [128, 128])


@dataclass(slots=True)
class DQNConfig:
    gamma: float = 0.99
    learning_rate: float = 1e-3
    batch_size: int = 64
    buffer_size: int = 50_000
    learning_starts: int = 1_000
    train_frequency: int = 1
    target_update_interval: int = 250
    gradient_clip_norm: float = 10.0
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 20_000
    double_dqn: bool = True


@dataclass(slots=True)
class TrainConfig:
    total_steps: int = 50_000
    seed: int = 42
    eval_interval: int = 5_000
    eval_episodes: int = 10
    checkpoint_interval: int = 10_000
    log_interval: int = 1_000
    device: str = "auto"
    artifact_dir: str = "artifacts/cartpole_dqn"


@dataclass(slots=True)
class ExperimentConfig:
    experiment_name: str
    env: EnvConfig
    algorithm: str
    network: NetworkConfig = field(default_factory=NetworkConfig)
    dqn: DQNConfig = field(default_factory=DQNConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _read_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).expanduser().open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected top-level mapping in config: {path}")
    return data


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    raw = _read_yaml(path)
    env = EnvConfig(**raw["env"])
    network = NetworkConfig(**raw.get("network", {}))
    dqn = DQNConfig(**raw.get("dqn", {}))
    train = TrainConfig(**raw.get("train", {}))
    return ExperimentConfig(
        experiment_name=raw["experiment_name"],
        env=env,
        algorithm=raw["algorithm"],
        network=network,
        dqn=dqn,
        train=train,
    )
