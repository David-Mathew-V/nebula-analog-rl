"""Gymnasium import shim.

The environment is the interface Stable-Baselines3 plugs into, so gymnasium is
a real dependency for training.  But the analytic designer, the differential
evolution baseline and the whole test suite have no business requiring an RL
stack to be installed, and they all construct the environment.  This module
provides just enough of ``gym.Env`` and ``spaces.Box`` to keep those paths
working when gymnasium is absent.

``HAVE_GYM`` tells callers which situation they are in.
"""

from __future__ import annotations

from typing import Any

try:  # pragma: no cover - import-path branch
    import gymnasium as gym
    from gymnasium import spaces

    Env = gym.Env
    Box = spaces.Box
    HAVE_GYM = True
    GYM_NAME = "gymnasium"
except ImportError:  # pragma: no cover
    try:
        import gym  # type: ignore
        from gym import spaces  # type: ignore

        Env = gym.Env
        Box = spaces.Box
        HAVE_GYM = True
        GYM_NAME = "gym"
    except ImportError:
        import numpy as np

        HAVE_GYM = False
        GYM_NAME = "none"

        class Env:  # type: ignore[no-redef]
            """Minimal stand-in with the gymnasium 5-tuple step API."""

            metadata: dict[str, Any] = {}
            action_space: Any = None
            observation_space: Any = None

            def reset(self, *, seed: int | None = None, options: dict | None = None):
                raise NotImplementedError

            def step(self, action):
                raise NotImplementedError

            def render(self):
                return None

            def close(self):
                return None

        class Box:  # type: ignore[no-redef]
            def __init__(self, low, high, shape=None, dtype=np.float32):
                self.dtype = dtype
                if shape is None:
                    self.low = np.asarray(low, dtype=dtype)
                    self.high = np.asarray(high, dtype=dtype)
                    self.shape = self.low.shape
                else:
                    self.shape = tuple(shape)
                    self.low = np.full(self.shape, low, dtype=dtype)
                    self.high = np.full(self.shape, high, dtype=dtype)
                self._rng = np.random.default_rng(0)

            def sample(self):
                lo = np.nan_to_num(self.low, neginf=-1.0)
                hi = np.nan_to_num(self.high, posinf=1.0)
                return self._rng.uniform(lo, hi).astype(self.dtype)

            def contains(self, x) -> bool:
                x = np.asarray(x)
                return (x.shape == self.shape and bool(np.all(x >= self.low))
                        and bool(np.all(x <= self.high)))

            def seed(self, seed: int | None = None):
                self._rng = np.random.default_rng(seed)

            def __repr__(self) -> str:
                return f"Box({self.shape})"


def require_gym(what: str = "this feature") -> None:
    if not HAVE_GYM:
        raise ImportError(
            f"{what} needs gymnasium. Install it with:  pip install gymnasium"
        )
