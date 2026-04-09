import numpy as np
import torch

from rl_lab.agents.dqn.replay import ReplayBuffer


def test_replay_buffer_sample_shapes() -> None:
    buffer = ReplayBuffer(capacity=32, obs_dim=4, device=torch.device("cpu"))
    for i in range(10):
        obs = np.full((4,), i, dtype=np.float32)
        buffer.add(obs, i % 2, 1.0, obs + 1, done=(i % 3 == 0))

    batch = buffer.sample(batch_size=8)
    assert batch.observations.shape == (8, 4)
    assert batch.actions.shape == (8,)
    assert batch.rewards.shape == (8,)
    assert batch.next_observations.shape == (8, 4)
    assert batch.dones.shape == (8,)
