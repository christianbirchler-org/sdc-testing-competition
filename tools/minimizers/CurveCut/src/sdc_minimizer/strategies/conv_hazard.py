"""Conv-hazard strategy: a hazard model pre-trained on other SensoDat roads.

speed_hazard learns its hazard model from the few hundred roads that
``Initialize`` streams. This strategy brings its hazard model with it: five 1D
convolutional networks (:mod:`sdc_minimizer.conv_net`), trained once, before the
submission, on 30,628 roads of 34 other SensoDat collections (Frenetic,
FreneticV and AmbieGen), never on ``campaign_11_frenetic``. Each network
learned from four fifths of those roads and stopped training on the other
fifth; their logits are averaged.

* **Inputs at every road point:** speed_hazard's inputs, with a speed model
  fitted once on 2,000 of those roads and stored with the networks; the speed
  model's road context (curvature 25 points behind to 50 ahead); the signed
  curvature; and a column that says which generator built the road. It is 0,
  "Frenetic", for every road the tool is asked about, as for SensoDat's.
* **The model:** the probability that the car first leaves the lane at each
  point, given it has not yet, as for curve_danger. A network sees about 62
  points behind and ahead of each point.
* **The answer**, as speed_hazard's: the road-start rule, then a failure when
  P(fail) reaches the threshold, at the median of P(first OOB at i | fail).
* **Initialize** chooses only that threshold, by the same calibration as
  speed_hazard (:func:`~sdc_minimizer.strategies.curve_danger.calibrated_threshold`),
  on the streamed roads. With fewer than :data:`MIN_EACH` failing or passing
  roads it keeps the built-in threshold, chosen the same way on the 866 roads
  of ``campaign_11_frenetic``. The networks' P(fail) is too low on those roads
  (they fail more often than the other collections' roads do), so the built-in
  threshold is about 0.28, not 0.5.
* **Other OOB thresholds:** the networks learned the 0.5 labels. At any other
  threshold this strategy is speed_hazard.

On SensoDat (5-fold cross-validation, 5 seeds) this strategy makes 79.1 %
right pass/fail decisions, 5.7 more per 100 tests than speed_hazard, and its
median distance to the true point is 2 road points instead of 6 to 7. It
answers in about 11 ms per road (speed_hazard: 1 to 2 ms), and Initialize
takes about 13 s on 866 roads. See ``experiments/README.md`` (Path 8).
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from importlib import resources

import numpy as np
from numpy.typing import NDArray

from sdc_minimizer.config import Settings
from sdc_minimizer.conv_net import ConvNets
from sdc_minimizer.domain import Points, Road, TestExecution
from sdc_minimizer.geometry import NO_OOB, cumulative_length, first_oob_road_index
from sdc_minimizer.road_start import start_outside_lane
from sdc_minimizer.speed_model import SpeedModel, road_context
from sdc_minimizer.strategies.base import Strategy
from sdc_minimizer.strategies.curve_danger import (
    CURVATURE_WINDOW,
    _sigmoid,
    calibrated_threshold,
    find_curves,
    first_oob_distribution,
    median_index,
)
from sdc_minimizer.strategies.speed_hazard import SpeedHazard

logger = logging.getLogger(__name__)

#: The model file, inside this package (written by ``path8_sequence_model.py --part export``).
MODEL_FILE = "conv_hazard.npz"
#: Initialize recalibrates the threshold only with at least this many failing and passing roads.
MIN_EACH = 10
#: Shortest road the inputs are defined for.
MIN_POINTS = 2 * CURVATURE_WINDOW + 1


@dataclass(frozen=True)
class ConvHazardModel:
    """Everything the strategy loads from :data:`MODEL_FILE`."""

    networks: ConvNets
    speed: SpeedModel
    #: The OOB threshold of the labels the networks learned.
    oob_threshold: float
    #: The built-in P(fail) threshold, used until Initialize chooses one.
    threshold: float
    #: The generator column's value for the roads the tool is asked about.
    generator: float

    @classmethod
    def load(cls, arrays: dict[str, NDArray[np.float64]]) -> ConvHazardModel:
        """Build the model from the file's arrays (see ``--part export``)."""
        speed = {k.removeprefix("speed/"): v for k, v in arrays.items() if k.startswith("speed/")}
        dilations = [int(d) for d in np.asarray(arrays["dilations"]).reshape(-1)]
        return cls(
            networks=ConvNets.from_arrays(arrays, int(arrays["nets"]), dilations),
            speed=SpeedModel.from_state(speed),
            oob_threshold=float(arrays["oob_threshold"]),
            threshold=float(arrays["threshold"]),
            generator=float(arrays["generator"]),
        )


@cache
def builtin_model() -> ConvHazardModel:
    """The model shipped in the package, loaded once per process."""
    path = resources.files("sdc_minimizer").joinpath("models", MODEL_FILE)
    with path.open("rb") as handle, np.load(handle, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    return ConvHazardModel.load(arrays)


class ConvHazard(Strategy):
    """Pre-trained convolutional hazard networks; Initialize only chooses the threshold."""

    name = "conv_hazard"
    description = (
        "Convolutional hazard networks pre-trained on 30,628 roads of other SensoDat "
        "collections; "
        "Initialize only chooses the pass/fail threshold."
    )

    def __init__(self, settings: Settings | None = None) -> None:
        super().__init__(settings)
        self.model = builtin_model()
        self.decision_threshold = self.model.threshold
        # speed_hazard's inputs, from the stored speed model.
        self.inputs = SpeedHazard(self.settings)
        self.inputs.speed = self.model.speed
        # The networks learned one OOB threshold's labels; at another, be speed_hazard.
        same = np.isclose(self.settings.oob_threshold, self.model.oob_threshold)
        self.fallback = None if same else SpeedHazard(self.settings)

    def point_features(self, points: Points) -> NDArray[np.float64]:
        """The networks' inputs at every road point: ``(points, inputs)``.

        Needs at least :data:`MIN_POINTS` points.
        """
        kappa = find_curves(points)[0]
        generator = np.full((len(points), 1), self.model.generator)
        return np.hstack(
            [
                self.inputs.point_features(points),
                road_context(kappa, cumulative_length(points)),
                10.0 * kappa[:, None],
                generator,
            ]
        )

    def hazard(self, points: Points) -> NDArray[np.float64]:
        """P(the car first leaves the lane at point i | it has not yet), for every point."""
        return _sigmoid(self.model.networks.logits(self.point_features(points)))

    def start_answer(self, points: Points) -> int | None:
        """The answer if the car starts outside the lane, else ``None``."""
        return start_outside_lane(points, oob_threshold=self.settings.oob_threshold)

    def fit(self, executions: Sequence[TestExecution]) -> None:
        """Choose the P(fail) threshold on the executed tests; the networks stay as they are."""
        if self.fallback is not None:
            logger.info(
                "%s: the networks learned OOB threshold %.2f, not %.2f; using speed_hazard",
                self.name,
                self.model.oob_threshold,
                self.settings.oob_threshold,
            )
            self.fallback.fit(executions)
            return
        oob_threshold = self.settings.oob_threshold
        roads, p_fail, failing = [], [], []
        for e in executions:
            if len(e.road) < MIN_POINTS or self.start_answer(e.road.points) is not None:
                continue  # the road-start rule or -1 answers these, not the threshold
            label = first_oob_road_index(e.road.points, e.trajectory.points, oob_threshold)
            roads.append(e)
            p_fail.append(1.0 - first_oob_distribution(self.hazard(e.road.points))[1])
            failing.append(label != NO_OOB)
        self.fit_decision(executions, roads, np.array(p_fail), np.array(failing, dtype=bool))

    def fit_decision(
        self,
        executions: Sequence[TestExecution],
        roads: Sequence[TestExecution],
        p_fail: NDArray[np.float64],
        failing: NDArray[np.bool_],
    ) -> bool:
        """Choose the threshold on the networks' P(fail); return whether Initialize chose it.

        Args:
            executions: Every executed test of ``Initialize``.
            roads: The ones the threshold learns from: long enough, and not
                answered by the road-start rule.
            p_fail: The networks' P(fail) of each of ``roads``.
            failing: Whether each of ``roads`` failed.
        """
        del executions  # conv_stack's local model learns from them; the threshold does not
        self.decision_threshold = self.model.threshold
        if min(int(failing.sum()), int((~failing).sum())) < MIN_EACH:
            logger.info(
                "%s: %d failing and %d passing training roads, fewer than %d of each; "
                "keeping the built-in threshold %.3f",
                self.name,
                int(failing.sum()),
                int((~failing).sum()),
                MIN_EACH,
                self.decision_threshold,
            )
            return False
        self.decision_threshold = calibrated_threshold(p_fail, failing)
        logger.info(
            "%s: threshold chosen on %d training roads (%d failing): predict an OOB when "
            "P(fail) >= %.3f (built-in: %.3f)",
            self.name,
            len(roads),
            int(failing.sum()),
            self.decision_threshold,
            self.model.threshold,
        )
        return True

    def decision_p_fail(self, points: Points, p_fail: float) -> float:
        """The P(fail) that :meth:`predict` compares with the threshold: the networks' own."""
        del points  # conv_stack also reads the road
        return p_fail

    def predict(self, road: Road) -> int:
        """The median first-OOB index if a failure is likely enough, else ``-1``."""
        if self.fallback is not None:
            return self.fallback.predict(road)
        start = self.start_answer(road.points)
        if start is not None:
            return start
        if len(road) < MIN_POINTS:
            return NO_OOB
        p_first, p_pass = first_oob_distribution(self.hazard(road.points))
        if self.decision_p_fail(road.points, 1.0 - p_pass) < self.decision_threshold:
            return NO_OOB
        return median_index(p_first)
