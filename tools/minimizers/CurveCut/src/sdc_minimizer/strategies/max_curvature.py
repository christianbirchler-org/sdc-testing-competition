"""First geometric heuristic: the car leaves the lane at the sharpest turn."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np

from sdc_minimizer.config import Settings
from sdc_minimizer.domain import Road, TestExecution
from sdc_minimizer.geometry import NO_OOB, first_oob_road_index, menger_curvature
from sdc_minimizer.strategies.base import Strategy

logger = logging.getLogger(__name__)


class MaxCurvature(Strategy):
    """Predict an OOB at the sharpest turn of the road, if that turn is sharp enough.

    Prediction:
        1. Compute the curvature at every road point (``geometry.menger_curvature``).
        2. If the largest curvature is below ``curvature_threshold``, answer ``-1``.
        3. Otherwise answer the index of that point, shifted by ``index_offset``.

    Learning (``fit``, optional): from the training executions we compute the
    official OOB label of each test, then

    * ``index_offset`` = median of (observed OOB index - sharpest-turn index)
      over failing tests: where the car leaves the lane relative to the apex;
    * ``curvature_threshold`` = the value that maximises F1 for "will fail".

    Without training data the defaults below are used.
    """

    name = "max_curvature"
    description = "Predicts an OOB at the sharpest turn if it is tighter than a learned radius."

    #: Neighbours on each side used for curvature. SensoDat roads have a point
    #: every ~0.9 m, so 5 points (~4.5 m) smooths out interpolation noise.
    CURVATURE_WINDOW = 5
    #: Without training data: predict a failure for turns tighter than this radius.
    DEFAULT_MIN_RADIUS_M = 14.0

    def __init__(self, settings: Settings | None = None) -> None:
        super().__init__(settings)
        self.curvature_threshold = 1.0 / self.DEFAULT_MIN_RADIUS_M
        self.index_offset = 0

    def _sharpest_turn(self, road: Road) -> tuple[int, float]:
        """Return ``(index, curvature)`` of the point with the highest absolute curvature."""
        curvature = np.abs(menger_curvature(road.points, self.CURVATURE_WINDOW))
        index = int(np.argmax(curvature))
        return index, float(curvature[index])

    def fit(self, executions: Sequence[TestExecution]) -> None:
        """Calibrate ``index_offset`` and ``curvature_threshold`` on executed tests."""
        usable = [e for e in executions if len(e.road) > 2 * self.CURVATURE_WINDOW]
        if not usable:
            logger.warning("max_curvature: no usable training data; keeping defaults")
            return

        peaks = [self._sharpest_turn(e.road) for e in usable]
        peak_index = np.array([index for index, _ in peaks])
        peak_curvature = np.array([value for _, value in peaks])
        observed = np.array(
            [
                first_oob_road_index(
                    e.road.points, e.trajectory.points, self.settings.oob_threshold
                )
                for e in usable
            ]
        )
        failing = observed != NO_OOB
        if not failing.any():
            # Nothing ever failed: a threshold above every curvature means "always pass".
            self.curvature_threshold = float("inf")
            logger.info("max_curvature: no failing tests in training data; always predicting -1")
            return

        self.index_offset = int(np.round(np.median(observed[failing] - peak_index[failing])))
        self.curvature_threshold = _best_f1_threshold(peak_curvature, failing)
        logger.info(
            "max_curvature: fitted on %d tests (%d failing): threshold radius %.1f m, offset %+d",
            len(usable),
            int(failing.sum()),
            self.threshold_radius_m,
            self.index_offset,
        )

    @property
    def threshold_radius_m(self) -> float:
        """Turn radius below which a failure is predicted (``inf`` = any road fails)."""
        return 1.0 / self.curvature_threshold if self.curvature_threshold > 0 else float("inf")

    def predict(self, road: Road) -> int:
        """Return the shifted index of the sharpest turn, or ``-1`` if it is gentle."""
        if len(road) <= 2 * self.CURVATURE_WINDOW:
            return NO_OOB  # too short to measure curvature
        index, curvature = self._sharpest_turn(road)
        if curvature < self.curvature_threshold:
            return NO_OOB
        return int(np.clip(index + self.index_offset, 0, len(road) - 1))


def _best_f1_threshold(scores: np.ndarray, positive: np.ndarray) -> float:
    """Return the threshold ``t`` maximising F1 of the rule ``score >= t``.

    Sorting once and using cumulative sums makes this O(n log n), so it stays
    fast for large training sets.
    """
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    true_positives = np.cumsum(positive[order])
    predicted_positives = np.arange(1, len(scores) + 1)
    f1 = 2 * true_positives / (predicted_positives + positive.sum())
    # Only cut where the score changes, so ties are all on the same side.
    is_cut = np.append(sorted_scores[:-1] != sorted_scores[1:], True)
    best = int(np.argmax(np.where(is_cut, f1, -1.0)))
    return float(sorted_scores[best])
