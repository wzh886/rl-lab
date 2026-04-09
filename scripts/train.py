from __future__ import annotations

import argparse

from rl_lab.config import load_experiment_config
from rl_lab.trainers.dqn_trainer import DQNTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a reinforcement learning agent.")
    parser.add_argument("--config", required=True, help="Path to YAML experiment config.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_experiment_config(args.config)
    trainer = DQNTrainer(config)
    try:
        summary = trainer.train()
        print(summary)
    finally:
        trainer.close()


if __name__ == "__main__":
    main()
