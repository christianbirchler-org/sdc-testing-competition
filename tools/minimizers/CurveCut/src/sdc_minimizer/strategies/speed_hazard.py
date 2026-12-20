"""Speed-hazard strategy: curve_danger, plus how fast the car arrives at each curve.

curve_danger describes every road point by the shape of its curve. Its weak
spot is speed: the same curve is harmless when the car is slow and a lane exit
when it is fast, and "metres of straight before the curve" is only a rough
stand-in for speed. This strategy fits a
:class:`~sdc_minimizer.speed_model.SpeedModel` on the trajectories streamed by
``Initialize``, then gives curve_danger's hazard model three more groups of
inputs at every road point:

* **C, curvature dynamics** (no speed model needed): how fast the curvature
  changes at the point, the fastest change within 10 points, and how strongly
  the road switches direction here.
* **S, speed**: the predicted speed, the cornering demand
  ``speed**2 x curvature`` (proportional to the sideways acceleration), and
  the fastest predicted speed over the previous 25 points.
* **E, curve entry** (in a curve and its exit zone; 0 elsewhere): the
  predicted speed at the curve's start and 10 points before it, the entry
  demand ``speed**2 / radius``, and the speed the car has to lose between the
  approach and the apex.
* **R, road start** (point 0 only): 1 if a later part of the road passes just
  behind the start, where cars sometimes roll back off the start (see
  :mod:`sdc_minimizer.road_start`).

The hazard model, the median answer and the check for a car that starts
outside the lane are curve_danger's. The pass/fail threshold is not.
curve_danger tunes it for the most right decisions on the training roads; that
counts only the few roads near the threshold, so it moves from one training set
to the next. This strategy predicts a failure when the road is more likely to
fail than to pass, by a calibration of P(fail) on all the training roads
(:func:`~sdc_minimizer.strategies.curve_danger.calibrated_threshold`). On
SensoDat that is about 0.50 at OOB threshold 0.5, where the probabilities are
honest, and about 0.40 at 0.25, where they are too low. Without
``Initialize``, or with too few trajectory samples to fit the speed model, the
strategy is curve_danger itself, threshold included.

On SensoDat (5-fold cross-validation, 5 seeds) this strategy makes 73.4 % right
pass/fail decisions, 1.9 more per 100 tests than curve_danger. It finds 45 % of
the failures instead of 35 %, and its median distance to the true point is 6.6
road points instead of 9.8. See ``experiments/README.md`` (Paths 1, 5 and 6).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from sdc_minimizer.config import Settings
from sdc_minimizer.domain import Points, TestExecution
from sdc_minimizer.geometry import (
    NO_OOB,
    cumulative_length,
    first_oob_position,
    nearest_road_point_index,
)
from sdc_minimizer.road_start import behind_start_input
from sdc_minimizer.speed_model import SpeedModel, shifted, speed_samples, window_stats
from sdc_minimizer.strategies.curve_danger import (
    CURVATURE_WINDOW,
    Curve,
    CurveDanger,
    calibrated_threshold,
    curve_zones,
    find_curves,
    point_features,
)

logger = logging.getLogger(__name__)

#: The input groups this strategy adds to curve_danger's (see the module docstring).
INPUT_GROUPS: tuple[str, ...] = ("C", "S", "E")


def hazard_inputs(
    kappa: NDArray[np.float64],
    curves: Sequence[Curve],
    speed: NDArray[np.float64],
    groups: Sequence[str] = INPUT_GROUPS,
) -> NDArray[np.float64]:
    """Return the extra hazard-model inputs of every road point, one row per point.

    Args:
        kappa: Signed curvature (1/m, positive = left), from :func:`find_curves`.
        curves: The road's curves, from :func:`find_curves`.
        speed: Predicted speed at every point (metres per trajectory sample).
        groups: Which of ``"C"``, ``"S"``, ``"E"`` to return. The columns always
            come in that order.
    """
    n = len(kappa)
    blocks: dict[str, NDArray[np.float64]] = {}
    if "C" in groups:
        rate = np.abs(np.gradient(kappa)) * 100
        before, _, _ = window_stats(kappa, -10, -1)
        after, _, _ = window_stats(kappa, 0, 10)
        blocks["C"] = np.column_stack(
            [
                rate,
                np.nanmax(shifted(rate, -10, 10), axis=0),
                np.maximum(0.0, -before * after) * 1e3,  # > 0 where the road switches direction
            ]
        )
    if "S" in groups:
        blocks["S"] = np.column_stack(
            [
                speed,
                speed**2 * np.abs(kappa) * 10,
                np.nanmax(shifted(speed, -25, 0), axis=0),
            ]
        )
    if "E" in groups:
        entry = np.zeros((n, 4))
        for curve, zone in curve_zones(curves, n):
            v_start = speed[curve.start]
            v_before = speed[max(0, curve.start - 10)]
            entry[zone] = (
                v_start,
                v_before,
                v_start**2 / curve.min_radius_m,
                v_before - speed[curve.apex],
            )
        blocks["E"] = entry
    return np.hstack([blocks[g] for g in ("C", "S", "E") if g in groups])


class SpeedHazard(CurveDanger):
    """curve_danger's hazard model, with inputs from a learned speed profile of the car."""

    name = "speed_hazard"
    description = (
        "curve_danger plus curvature dynamics and the car's speed into each curve, "
        "learned from the Initialize trajectories."
    )

    def __init__(self, settings: Settings | None = None) -> None:
        super().__init__(settings)
        self.speed = self.new_speed_model()

    def new_speed_model(self) -> SpeedModel:
        """Return an unfitted speed model, the one :meth:`fit` trains."""
        return SpeedModel()

    def point_features(self, points: Points) -> NDArray[np.float64]:
        """curve_danger's inputs, plus groups C, S, E and R once the speed model is fitted."""
        if not self.speed.is_fitted or len(points) < 2 * CURVATURE_WINDOW + 1:
            return point_features(points)
        found = find_curves(points)
        kappa, curves = found
        speed = self.speed.predict(kappa, cumulative_length(points))
        return np.hstack(
            [
                point_features(points, found),
                hazard_inputs(kappa, curves, speed),
                self.start_inputs(points),
            ]
        )

    def start_inputs(self, points: Points) -> NDArray[np.float64]:
        """Group R, the road start: one column, see :func:`behind_start_input`."""
        return behind_start_input(points)

    def choose_threshold(self, p_fail: NDArray[np.float64], failing: NDArray[np.bool_]) -> float:
        """Return the calibrated threshold, or curve_danger's tuned one without the speed model."""
        if self.speed.is_fitted:
            return calibrated_threshold(p_fail, failing)
        return super().choose_threshold(p_fail, failing)

    def fit(self, executions: Sequence[TestExecution]) -> None:
        """Fit the speed model on the trajectories, then the hazard model on all inputs."""
        # Start from curve_danger's built-in state, so inputs and weights always match.
        self.speed = self.new_speed_model()
        self.use_builtin_model()
        usable = [e for e in executions if len(e.road) >= 2 * CURVATURE_WINDOW + 1]
        if not usable:
            logger.warning("%s: no usable training data; keeping defaults", self.name)
            return
        threshold = self.settings.oob_threshold
        firsts = [first_oob_position(e.road.points, e.trajectory.points, threshold) for e in usable]
        labels = [
            NO_OOB if k is None else nearest_road_point_index(e.road.points, e.trajectory.points[k])
            for e, k in zip(usable, firsts, strict=True)
        ]
        if any(label != NO_OOB for label in labels):
            kappas = [find_curves(e.road.points)[0] for e in usable]
            lengths = [cumulative_length(e.road.points) for e in usable]
            samples = [
                speed_samples(e.road.points, e.trajectory.points, k)
                for e, k in zip(usable, firsts, strict=True)
            ]
            if not self.speed.fit(kappas, lengths, samples):
                logger.warning(
                    "%s: too few trajectory samples; using curve_danger's inputs", self.name
                )
        self.fit_hazard(usable, labels)
