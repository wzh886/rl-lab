from __future__ import annotations

import json
from collections import deque
from pathlib import Path

from tqdm import trange

from rl_lab.agents.dqn.agent import DQNAgent
from rl_lab.config import ExperimentConfig
from rl_lab.envs.factory import make_env
from rl_lab.evaluation import evaluate_policy
from rl_lab.utils.checkpoint import save_checkpoint
from rl_lab.utils.device import resolve_device
from rl_lab.utils.logging import JsonlLogger, to_serializable
from rl_lab.utils.seeding import set_seed


class DQNTrainer:
    def __init__(self, config: ExperimentConfig):
        if config.algorithm.lower() != "dqn":
            raise ValueError(f"Unsupported algorithm: {config.algorithm}")
        self.config = config
        self.device = resolve_device(config.train.device)
        self.artifact_dir = Path(config.train.artifact_dir)
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

        self.train_env = make_env(config.env)
        self.eval_env = make_env(config.env)
        self.agent = DQNAgent(
            obs_dim=self.train_env.obs_dim,
            action_dim=self.train_env.action_dim,
            config=config.dqn,
            network_config=config.network,
            device=self.device,
        )
        self.logger = JsonlLogger(self.artifact_dir / "metrics.jsonl")

    def epsilon_at_step(self, step: int) -> float:
        cfg = self.config.dqn
        fraction = min(step / cfg.epsilon_decay_steps, 1.0)
        return cfg.epsilon_start + fraction * (cfg.epsilon_end - cfg.epsilon_start)

    def train(self) -> dict:
        set_seed(self.config.train.seed)
        with (self.artifact_dir / "config.snapshot.json").open("w", encoding="utf-8") as handle:
            json.dump(to_serializable(self.config), handle, indent=2)

        observation = self.train_env.reset(seed=self.config.train.seed)
        episode_return = 0.0
        episode_length = 0
        recent_returns: deque[float] = deque(maxlen=20)
        best_eval_return = float("-inf")

        progress = trange(1, self.config.train.total_steps + 1, desc="training", leave=False)
        for step in progress:
            epsilon = self.epsilon_at_step(step)
            action = self.agent.act(observation, epsilon=epsilon)
            result = self.train_env.step(action)
            done = result.terminated or result.truncated
            self.agent.observe(observation, action, result.reward, result.observation, done)
            learn_metrics = self.agent.maybe_learn(step)

            observation = result.observation
            episode_return += result.reward
            episode_length += 1

            if done:
                recent_returns.append(episode_return)
                self.logger.log(
                    {
                        "kind": "train_episode",
                        "global_step": step,
                        "episode_return": episode_return,
                        "episode_length": episode_length,
                        "epsilon": epsilon,
                    }
                )
                observation = self.train_env.reset()
                episode_return = 0.0
                episode_length = 0

            if learn_metrics and step % self.config.train.log_interval == 0:
                payload = {
                    "kind": "optimization",
                    "global_step": step,
                    "epsilon": epsilon,
                    **learn_metrics,
                }
                self.logger.log(payload)
                progress.set_postfix({"eps": f"{epsilon:.3f}", "loss": f"{learn_metrics['loss']:.4f}"})

            if step % self.config.train.eval_interval == 0:
                eval_metrics = evaluate_policy(
                    env=self.eval_env,
                    agent=self.agent,
                    episodes=self.config.train.eval_episodes,
                    seed=self.config.train.seed + 10_000,
                )
                eval_payload = {"kind": "evaluation", "global_step": step, **eval_metrics}
                self.logger.log(eval_payload)
                if eval_metrics["return_mean"] > best_eval_return:
                    best_eval_return = eval_metrics["return_mean"]
                    self._save_agent(step, tag="best")

            if step % self.config.train.checkpoint_interval == 0:
                self._save_agent(step, tag=f"step_{step}")

        self._save_agent(self.config.train.total_steps, tag="last")
        summary = {
            "best_eval_return": best_eval_return,
            "recent_return_mean": float(sum(recent_returns) / max(len(recent_returns), 1)),
            "artifact_dir": str(self.artifact_dir),
        }
        with (self.artifact_dir / "summary.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        return summary

    def _save_agent(self, global_step: int, tag: str) -> None:
        save_checkpoint(
            self.artifact_dir / f"checkpoint_{tag}.pt",
            {
                "global_step": global_step,
                "agent": self.agent.state_dict(),
                "experiment_name": self.config.experiment_name,
            },
        )

    def close(self) -> None:
        self.train_env.close()
        self.eval_env.close()
