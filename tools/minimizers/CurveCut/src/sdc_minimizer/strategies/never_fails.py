"""Baseline: always predict that the test passes."""

from __future__ import annotations

from sdc_minimizer.domain import Road
from sdc_minimizer.geometry import NO_OOB
from sdc_minimizer.strategies.base import Strategy


class NeverFails(Strategy):
    """Always answer ``-1``.

    This baseline is stronger than it looks: in SensoDat's campaign_11_frenetic
    about two thirds of the tests pass, so it is *exactly* right on all of them.
    Any real strategy has to beat it.
    """

    name = "never_fails"
    description = "Always predicts -1 (pass). The baseline to beat when most tests pass."

    def predict(self, road: Road) -> int:
        """Return ``-1`` whatever the road looks like."""
        return NO_OOB
