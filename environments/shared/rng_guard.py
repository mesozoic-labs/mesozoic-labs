"""Save and restore random streams before importing optional diagnostic dependencies."""

from __future__ import annotations

import random
from typing import Any

import numpy as np


def _same_numpy_state(first: Any, second: Any) -> bool:
    return first[0] == second[0] and np.array_equal(first[1], second[1]) and tuple(first[2:]) == tuple(second[2:])


class GlobalRngGuard:
    """Snapshot the global generators on entry and restore them bit for bit on exit; ``changed`` says if any moved.

    ``numpy.random``'s legacy global state, ``random``'s, torch's CPU
    generator and, once CUDA is initialised, every CUDA device's.
    """

    def __init__(self) -> None:
        self.changed = False

    def __enter__(self) -> GlobalRngGuard:
        self._numpy = np.random.get_state()
        self._python = random.getstate()
        self._torch: Any = None
        self._cuda: Any = None
        try:
            import torch
        except ImportError:
            return self
        self._torch = torch.get_rng_state()
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            self._cuda = torch.cuda.get_rng_state_all()
        return self

    def __exit__(self, *exc: object) -> None:
        changed = not _same_numpy_state(np.random.get_state(), self._numpy) or random.getstate() != self._python
        np.random.set_state(self._numpy)
        random.setstate(self._python)
        if self._torch is not None:
            import torch

            changed = changed or not torch.equal(torch.get_rng_state(), self._torch)
            torch.set_rng_state(self._torch)
            if self._cuda is not None:
                now = torch.cuda.get_rng_state_all()
                changed = changed or any(not torch.equal(a, b) for a, b in zip(now, self._cuda))
                torch.cuda.set_rng_state_all(self._cuda)
        self.changed = changed
