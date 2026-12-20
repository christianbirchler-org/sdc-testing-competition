"""Baseline: a uniformly random answer (sanity check for the metrics)."""

from __future__ import annotations

import random

from sdc_minimizer.config import Settings
from sdc_minimizer.domain import Road
from sdc_minimizer.strategies.base import Strategy


class RandomPoint(Strategy):
    """Pick an answer uniformly from ``[-1, len(road) - 1]``.

    This mirrors the organizers' ``random_baseline_python`` tool. Any strategy
    that does not clearly beat it has learned nothing. Set ``SDC_SEED`` (or
    ``--seed``) to make the answers reproducible.
    """

    name = "random_point"
    description = "Uniformly random index in [-1, n-1], like the organizers' random baseline."

    def __init__(self, settings: Settings | None = None) -> None:
        super().__init__(settings)
        # A private generator: seeding it does not affect other code using `random`.
        self._rng = random.Random(self.settings.seed)

    def predict(self, road: Road) -> int:
        """Return a random index, or ``-1``."""
        return self._rng.randint(-1, len(road) - 1)
