from __future__ import annotations

from typing import Protocol

import numpy as np


class ValueAgent(Protocol):
    def act(self, observation: np.ndarray, epsilon: float = 0.0) -> int: ...

    def observe(
        self,
        observation: np.ndarray,
        action: int,
        reward: float,
        next_observation: np.ndarray,
        done: bool,
    ) -> None: ...

    def maybe_learn(self, global_step: int) -> dict[str, float]: ...
