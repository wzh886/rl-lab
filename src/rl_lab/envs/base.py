from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(slots=True)
class StepResult:
    observation: np.ndarray
    reward: float
    terminated: bool
    truncated: bool
    info: dict


class EnvAdapter(Protocol):
    @property
    def obs_dim(self) -> int: ...

    @property
    def action_dim(self) -> int: ...

    def reset(self, seed: int | None = None) -> np.ndarray: ...

    def step(self, action: int) -> StepResult: ...

    def sample_action(self) -> int: ...

    def close(self) -> None: ...
