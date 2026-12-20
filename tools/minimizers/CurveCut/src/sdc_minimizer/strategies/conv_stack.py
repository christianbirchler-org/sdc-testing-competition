"""Conv-stack strategy: conv_hazard's networks, corrected by a model of the campaign itself.

conv_hazard's networks never saw the campaign they are asked about. Where it
differs from the 34 collections they learned from, a model fitted in
``Initialize`` knows what they cannot. On ``campaign_11_frenetic`` the networks
call 446 roads safe (P(fail) below 0.1), and 10.8 % of those fail: on the
Frenetic roads they learned from, 2.9 % do. This strategy keeps the networks
and lets ``Initialize`` correct their pass/fail decision:

* **Initialize** fits speed_hazard on the streamed tests, as speed_hazard
  itself does. Then a logistic regression of each road's outcome on the two
  models' P(fail), in logit, learns three numbers:
  ``P(the road fails) = sigmoid(w0 + w1 logit(p_networks) + w2 logit(p_speed_hazard))``.
  The threshold is the calibrated one on that probability.
* **The answer:** the road-start rule; then a failure when the combined P(fail)
  reaches the threshold, at the networks' median, as conv_hazard answers. The
  networks place the failure better: a median distance of 2 road points,
  against 6 to 7 for speed_hazard.
* **When it is conv_hazard:** without ``Initialize``, or with fewer than
  :data:`~sdc_minimizer.strategies.conv_hazard.MIN_EACH` failing or passing
  roads (the built-in threshold), and when the regression does not give both
  models a positive weight (the networks' calibrated threshold).
* **Other OOB thresholds:** speed_hazard, as for conv_hazard.

On SensoDat (5-fold cross-validation, 10 seeds) this strategy makes 80.35 %
right pass/fail decisions, 1.1 more per 100 tests than conv_hazard, and more
than 80 % in 9 of the 10 seeds, with the same answers' distance to the true
point. On the 20 Frenetic campaigns the networks learned from, the correction
changes nothing on average (-0.07 points): it helps where the campaign is new
to the networks. In the image, Initialize on 866 tests takes about 18 s
(conv_hazard: about 13 s), and an answer about 11 ms, as conv_hazard's. See
``experiments/README.md`` (Path 9).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from sdc_minimizer.config import Settings
from sdc_minimizer.domain import Points, TestExecution
from sdc_minimizer.strategies.conv_hazard import ConvHazard
from sdc_minimizer.strategies.curve_danger import (
    _sigmoid,
    calibrated_threshold,
    first_oob_distribution,
    fit_logistic,
)
from sdc_minimizer.strategies.speed_hazard import SpeedHazard

logger = logging.getLogger(__name__)


def stack_inputs(p_networks: NDArray[np.float64], p_local: NDArray[np.float64]) -> NDArray:
    """The regression's inputs: a constant and both models' P(fail) in logit."""
    p = np.clip(np.column_stack([p_networks, p_local]), 1e-6, 1.0 - 1e-6)
    return np.column_stack([np.ones(len(p)), np.log(p / (1.0 - p))])


def fit_stack(
    p_networks: NDArray[np.float64], p_local: NDArray[np.float64], failing: NDArray[np.bool_]
) -> NDArray[np.float64] | None:
    """The weights ``(w0, w1, w2)`` of the combined P(fail), or ``None`` without two positive ones.

    A model with a weight of zero or less adds nothing, or contradicts the
    other; the networks then decide alone.
    """
    weights = fit_logistic(stack_inputs(p_networks, p_local), failing.astype(np.float64))
    if not (weights[1] > 0 and weights[2] > 0):
        return None
    return weights


class ConvStack(ConvHazard):
    """conv_hazard's networks, combined in Initialize with a speed_hazard fitted on the campaign."""

    name = "conv_stack"
    description = (
        "conv_hazard's pre-trained networks, combined with a speed_hazard fitted on the "
        "Initialize tests to decide pass or fail; the networks place the failure."
    )

    def __init__(self, settings: Settings | None = None) -> None:
        super().__init__(settings)
        #: speed_hazard fitted on the Initialize tests, and the combination's weights.
        self.local: SpeedHazard | None = None
        self.weights: NDArray[np.float64] | None = None

    def fit_decision(
        self,
        executions: Sequence[TestExecution],
        roads: Sequence[TestExecution],
        p_fail: NDArray[np.float64],
        failing: NDArray[np.bool_],
    ) -> bool:
        """conv_hazard's threshold, then the combination with a local speed_hazard if it helps."""
        self.local = self.weights = None
        if not super().fit_decision(executions, roads, p_fail, failing):
            return False
        local = SpeedHazard(self.settings)
        local.fit(executions)
        if not local.is_trained:
            logger.info(
                "%s: speed_hazard could not be fitted; the networks decide alone", self.name
            )
            return True
        p_local = np.array([self.local_p_fail(local, e.road.points) for e in roads])
        weights = fit_stack(p_fail, p_local, failing)
        if weights is None:
            logger.info(
                "%s: speed_hazard adds nothing to the networks here; they decide alone", self.name
            )
            return True
        self.local, self.weights = local, weights
        combined = _sigmoid(stack_inputs(p_fail, p_local) @ weights)
        self.decision_threshold = calibrated_threshold(combined, failing)
        logger.info(
            "%s: P(fail) = sigmoid(%.3f + %.3f logit(networks) + %.3f logit(speed_hazard)); "
            "predict an OOB when it is >= %.3f",
            self.name,
            *weights,
            self.decision_threshold,
        )
        return True

    @staticmethod
    def local_p_fail(local: SpeedHazard, points: Points) -> float:
        """speed_hazard's P(fail) of a road."""
        return 1.0 - first_oob_distribution(local.hazard(points))[1]

    def decision_p_fail(self, points: Points, p_fail: float) -> float:
        """The combined P(fail), or the networks' own before Initialize combines them."""
        if self.local is None or self.weights is None:
            return p_fail
        inputs = stack_inputs(np.array([p_fail]), np.array([self.local_p_fail(self.local, points)]))
        return float(_sigmoid(inputs @ self.weights)[0])
