from pathlib import Path

from rl_lab.config import load_experiment_config


def test_load_experiment_config() -> None:
    config = load_experiment_config(Path("configs/cartpole_dqn.yaml"))
    assert config.experiment_name == "cartpole-dqn-baseline"
    assert config.env.id == "CartPole-v1"
    assert config.algorithm == "dqn"
    assert config.network.hidden_sizes == [128, 128]
