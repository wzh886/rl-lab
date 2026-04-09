from __future__ import annotations

import argparse

from rl_lab.agents.dqn.agent import DQNAgent
from rl_lab.config import load_experiment_config
from rl_lab.envs.factory import make_env
from rl_lab.evaluation import evaluate_policy
from rl_lab.utils.checkpoint import load_checkpoint
from rl_lab.utils.device import resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a saved DQN checkpoint.")
    parser.add_argument("--config", required=True, help="Path to YAML experiment config.")
    parser.add_argument("--checkpoint", required=True, help="Path to a saved checkpoint.")
    parser.add_argument("--episodes", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_experiment_config(args.config)
    device = resolve_device(config.train.device)
    env = make_env(config.env)
    try:
        agent = DQNAgent(
            obs_dim=env.obs_dim,
            action_dim=env.action_dim,
            config=config.dqn,
            network_config=config.network,
            device=device,
        )
        checkpoint = load_checkpoint(args.checkpoint, map_location=str(device))
        agent.load_state_dict(checkpoint["agent"])
        metrics = evaluate_policy(env, agent, episodes=args.episodes, seed=config.train.seed + 50_000)
        print(metrics)
    finally:
        env.close()


if __name__ == "__main__":
    main()
