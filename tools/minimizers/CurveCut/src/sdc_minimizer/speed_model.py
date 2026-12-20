"""A learned model of how fast the autopilot drives each point of a road.

``Initialize`` streams executed tests *with the car's trajectory*. On SensoDat
that is about 75 thousand car positions, against only 299 failures. The
:class:`SpeedModel` learns from those positions how fast the car drives, given
the shape of the road around it, and predicts that speed at every point of a
new road.

The trajectory has no time stamps, but it is recorded at a fixed rate, so the
distance between two consecutive car positions is proportional to the speed.
That distance (metres per trajectory sample) is what we call the speed.

The model is a :class:`SplineRidge`: an additive model of linear splines on the
road's curvature around the point. It uses numpy only and fits in one linear
solve. On unseen SensoDat roads it explains 82 % of the speed variance.

Optionally (``SpeedModel(physics=True)``), the splines also get the speed of a
physics profile of the road (:mod:`sdc_minimizer.physics_profile`). That
explains 85 %, as much as scikit-learn gradient boosting, and ranks the roads a
little better, but it does not make more right pass/fail decisions, so it is
off by default (``experiments/path7_physics_speed.py``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from sdc_minimizer.domain import Points
from sdc_minimizer.physics_profile import SENSODAT_PROFILE, PhysicsProfile

#: Road-point windows, relative to the point, that describe the road around it:
#: three ahead (near, middle, far) and two behind.
CONTEXT_WINDOWS: tuple[tuple[int, int], ...] = ((0, 10), (10, 25), (25, 50), (-10, -1), (-25, -11))


def shifted(values: NDArray[np.float64], a: int, b: int) -> NDArray[np.float64]:
    """Return an array whose row ``j`` holds ``values[i + a + j]`` for every ``i``.

    The shape is ``(b - a + 1, n)``. Positions past either end of the road are
    NaN, so window statistics only use real points.
    """
    n = len(values)
    if n == 0:
        return np.full((b - a + 1, 0), np.nan)
    pad = max(abs(a), abs(b))
    padded = np.concatenate([np.full(pad, np.nan), values, np.full(pad, np.nan)])
    # Row r of the sliding view is padded[r : r + n], i.e. values shifted by r - pad.
    return np.ascontiguousarray(sliding_window_view(padded, n)[pad + a : pad + b + 1])


def window_stats(
    values: NDArray[np.float64], a: int, b: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return, over the window ``[i + a, i + b]`` of every point ``i``, three arrays.

    They are the mean, the largest ``|value|``, and the signed value at that
    largest magnitude. All three are 0 where the window lies outside the road.
    """
    return _stats(shifted(values, a, b))


def _stats(
    window: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """:func:`window_stats` of a :func:`shifted` array (one column per point)."""
    n = window.shape[1]
    mean, absmax, signed = np.zeros(n), np.zeros(n), np.zeros(n)
    present = ~np.isnan(window)
    count = present.sum(axis=0)
    valid = count > 0
    if valid.any():
        filled = np.where(present[:, valid], window[:, valid], 0.0)
        mean[valid] = filled.sum(axis=0) / count[valid]
        pick = np.argmax(np.abs(filled), axis=0)
        signed[valid] = filled[pick, np.arange(filled.shape[1])]
        absmax[valid] = np.abs(signed[valid])
    return mean, absmax, signed


def road_context(kappa: NDArray[np.float64], s: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return the ``(n, 18)`` road description of every point: the speed model's input.

    Args:
        kappa: Signed curvature at every point (1/m, positive = left).
        s: Distance of every point from the start of the road (m).

    The columns are the distance from the start, the signed curvature and its
    size, and for each of :data:`CONTEXT_WINDOWS` the mean, largest size and
    signed peak of the curvature.
    """
    first = min(a for a, _ in CONTEXT_WINDOWS)
    last = max(b for _, b in CONTEXT_WINDOWS)
    around = shifted(kappa, first, last)  # every window is a block of its rows
    cols = [s / 100.0, 10 * kappa, 10 * np.abs(kappa)]
    for a, b in CONTEXT_WINDOWS:
        mean, absmax, signed = _stats(around[a - first : b - first + 1])
        cols += [10 * mean, 10 * absmax, 10 * signed]
    return np.column_stack(cols)


class SplineRidge:
    """Additive regression ``y = b + sum_j f_j(x_j)``, each ``f_j`` a linear spline.

    Every input gets its own linear term plus hinge terms ``max(0, x - knot)``
    at training quantiles, so each input's effect can bend. A small ridge
    penalty keeps the fit stable. The fit is one linear solve; there is no
    iteration and no randomness.
    """

    def __init__(self, knots: int = 8, alpha: float = 10.0) -> None:
        self.knots = knots
        self.alpha = alpha

    def _basis(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the columns ``x_j, max(0, x_j - knot_j1), ..., x_{j+1}, ...`` in that order."""
        # Row-major like the input, so sums over samples are always added in the same order.
        basis = np.ascontiguousarray(x[:, self.input_])
        hinge = self.hinge_
        basis[:, hinge] = np.maximum(0.0, basis[:, hinge] - self.knot_[hinge])
        return basis

    def fit(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> SplineRidge:
        """Fit on inputs ``x`` (rows = samples) and targets ``y``; return ``self``."""
        quantiles = np.linspace(0, 1, self.knots + 2)[1:-1]
        # One linear column per input, followed by one hinge column per knot.
        inputs, knots = [], []
        for j in range(x.shape[1]):
            column_knots = np.unique(np.quantile(x[:, j], quantiles)) if self.knots else []
            inputs += [j] * (1 + len(column_knots))
            knots += [np.nan, *column_knots]
        self.input_ = np.array(inputs)
        self.knot_ = np.array(knots, dtype=np.float64)
        self.hinge_ = ~np.isnan(self.knot_)
        basis = self._basis(x)
        self.mean_ = basis.mean(axis=0)
        spread = basis.std(axis=0)
        self.std_ = np.where(spread > 1e-12, spread, 1.0)
        z = (basis - self.mean_) / self.std_
        self.intercept_ = float(y.mean())
        gram = z.T @ z + self.alpha * np.eye(z.shape[1])
        self.coef_ = np.linalg.solve(gram, z.T @ (y - self.intercept_))
        return self

    def predict(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the predictions for inputs ``x``."""
        return self.intercept_ + ((self._basis(x) - self.mean_) / self.std_) @ self.coef_

    def state(self) -> dict[str, NDArray[np.float64]]:
        """The fitted model as plain arrays, to store it in a file (see :meth:`from_state`)."""
        return {
            "input": self.input_.astype(np.float64),
            "knot": self.knot_,
            "mean": self.mean_,
            "std": self.std_,
            "intercept": np.array([self.intercept_]),
            "coef": self.coef_,
        }

    @classmethod
    def from_state(cls, state: Mapping[str, NDArray[np.float64]]) -> SplineRidge:
        """The fitted model that :meth:`state` returned; it predicts exactly the same."""
        ridge = cls()
        ridge.input_ = np.asarray(state["input"]).astype(np.int64)
        ridge.knot_ = np.asarray(state["knot"], dtype=np.float64)
        ridge.hinge_ = ~np.isnan(ridge.knot_)
        ridge.mean_ = np.asarray(state["mean"], dtype=np.float64)
        ridge.std_ = np.asarray(state["std"], dtype=np.float64)
        ridge.intercept_ = float(np.asarray(state["intercept"]).reshape(-1)[0])
        ridge.coef_ = np.asarray(state["coef"], dtype=np.float64)
        return ridge


@dataclass(frozen=True)
class SpeedSamples:
    """What one executed test teaches the speed model, up to its first OOB.

    Attributes:
        at: Nearest road point of each sample.
        speed: Metres from that car position to the next one.
    """

    at: NDArray[np.int64]
    speed: NDArray[np.float64]


def nearest_indices(road: Points, positions: Points) -> NDArray[np.int64]:
    """Return the nearest road point of every position (first index on ties)."""
    d2 = ((positions[:, None, :] - road[None, :, :]) ** 2).sum(axis=2)
    return np.argmin(d2, axis=1)


def speed_samples(road: Points, trajectory: Points, first_oob: int | None) -> SpeedSamples:
    """Return the speed samples of one execution.

    Args:
        road: The road points.
        trajectory: The car positions, in driving order.
        first_oob: Trajectory index of the first OOB position, or ``None`` if the
            test passed. Samples stop there: so did the simulation.
    """
    last = len(trajectory) - 1 if first_oob is None else first_oob
    if last < 1 or len(road) < 2:
        return SpeedSamples(np.zeros(0, dtype=np.int64), np.zeros(0))
    positions = trajectory[: last + 1]
    return SpeedSamples(
        at=nearest_indices(road, positions)[:-1],
        speed=np.linalg.norm(np.diff(positions, axis=0), axis=1),
    )


class SpeedModel:
    """Predict the car's speed at every point of a road, from the road's shape.

    Args:
        physics: Whether the splines also get the physics profile's speed as an
            input (see :mod:`sdc_minimizer.physics_profile`). Off by default.
    """

    #: With fewer samples than this the model stays unfitted.
    MIN_SAMPLES = 500
    #: Profile evaluations allowed to refit the physics profile in :meth:`fit`.
    PHYSICS_EVALUATIONS = 100

    def __init__(self, physics: bool = False) -> None:
        self.use_physics = physics
        self.physics: PhysicsProfile | None = None
        self.model: SplineRidge | None = None

    @property
    def is_fitted(self) -> bool:
        """Whether :meth:`predict` is available."""
        return self.model is not None

    def fit(
        self,
        kappas: Sequence[NDArray[np.float64]],
        lengths: Sequence[NDArray[np.float64]],
        samples: Sequence[SpeedSamples],
    ) -> bool:
        """Fit the model; return whether there were enough samples.

        Args:
            kappas: Signed curvature at every point of each training road (1/m).
            lengths: Distance of every point from the start of its road (m).
            samples: :func:`speed_samples` of each training road, in the same order.
        """
        self.model, self.physics = None, None
        if sum(len(s.speed) for s in samples) < self.MIN_SAMPLES:
            return False
        if self.use_physics:
            self.physics = self.fit_physics(kappas, lengths, samples)
        roads = zip(kappas, lengths, samples, strict=True)
        x = np.vstack([self.inputs(kappa, s)[sample.at] for kappa, s, sample in roads])
        y = np.concatenate([sample.speed for sample in samples])
        self.model = SplineRidge().fit(x, y)
        return True

    def fit_physics(
        self,
        kappas: Sequence[NDArray[np.float64]],
        lengths: Sequence[NDArray[np.float64]],
        samples: Sequence[SpeedSamples],
    ) -> PhysicsProfile:
        """Return the physics profile refitted to the samples, from the SensoDat values."""
        return SENSODAT_PROFILE.fitted(
            kappas, lengths, [(s.at, s.speed) for s in samples], self.PHYSICS_EVALUATIONS
        )

    def inputs(self, kappa: NDArray[np.float64], s: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the spline model's inputs at every road point: one row per point.

        They are :func:`road_context` and, if the physics profile is fitted, its speed.
        """
        context = road_context(kappa, s)
        if self.physics is None:
            return context
        return np.column_stack([context, self.physics.speed(kappa, s)])

    def predict(self, kappa: NDArray[np.float64], s: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the predicted speed at every point of a road.

        Args:
            kappa: Signed curvature at every point (1/m).
            s: Distance of every point from the start of the road (m).
        """
        if self.model is None:
            raise RuntimeError("SpeedModel.predict called before a successful fit")
        return self.model.predict(self.inputs(kappa, s))

    def state(self) -> dict[str, NDArray[np.float64]]:
        """The fitted model as plain arrays, to store it in a file (see :meth:`from_state`).

        Raises:
            RuntimeError: Before a successful fit.
            ValueError: With the physics profile, which is not stored.
        """
        if self.model is None:
            raise RuntimeError("SpeedModel.state called before a successful fit")
        if self.physics is not None:
            raise ValueError("a speed model with the physics profile cannot be stored")
        return self.model.state()

    @classmethod
    def from_state(cls, state: Mapping[str, NDArray[np.float64]]) -> SpeedModel:
        """A fitted speed model (without the physics profile) from :meth:`state`'s arrays."""
        model = cls()
        model.model = SplineRidge.from_state(state)
        return model
