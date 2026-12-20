"""A physics speed profile of a road, the classic way racing-line tools compute it.

The autopilot drives about as fast as the road allows. Three rules give a speed
at every road point from the road's shape alone:

1. **A speed limit from the curvature.** In a curve the car's sideways
   acceleration, ``speed**2 x curvature``, stays below a limit. So the speed
   stays below ``sqrt(limit / curvature)``, and below a top speed everywhere.
   The curvature is smoothed along the road first, much more behind the point
   than ahead of it: the car cuts corners, and it is still slow just after a
   curve.
2. **Acceleration.** The car starts from rest at the first road point, and
   ``speed**2`` grows by at most ``2 x accel`` per metre.
3. **Braking.** Before a curve the car brakes at a limited rate, so that it
   reaches the curve's speed limit in time.

Both passes are running minima over the road (no loop over its points), so a
road takes microseconds. Speeds are in metres per trajectory sample, as in
:mod:`sdc_minimizer.speed_model`, and accelerations in metres per sample².

:meth:`PhysicsProfile.fitted` fits the six parameters to the car's speed in
the ``Initialize`` trajectories (least squares, Nelder-Mead).

``SpeedModel(physics=True)`` gives the profile to the spline speed model as one
more input. On unseen SensoDat roads that lifts the speed R² from 0.82 to 0.85,
as high as gradient boosting, and the pass/fail AUC from 0.766 to 0.772 in
every seed. The right pass/fail decisions stay the same, so the strategies do
not use it yet (``experiments/README.md``, Path 7).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import astuple, dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

#: Smallest smoothing width (road points), so that every width stays usable.
MIN_WIDTH = 0.05


@lru_cache(maxsize=16)
def smoothing_matrix(n: int, behind: float, ahead: float) -> NDArray[np.float64]:
    """Return the ``(n, n)`` matrix that smooths a road profile with an uneven Gaussian.

    Row ``i`` weighs point ``j`` by ``exp(-((j - i) / width)**2 / 2)``, where the
    width is ``behind`` for the points before ``i`` and ``ahead`` for the others.
    Each row sums to 1, so the ends of the road average the points they have.
    """
    offset = np.arange(n)[None, :] - np.arange(n)[:, None]
    width = np.where(offset >= 0, max(ahead, MIN_WIDTH), max(behind, MIN_WIDTH))
    weights = np.exp(-0.5 * (offset / width) ** 2)
    matrix = weights / weights.sum(axis=1, keepdims=True)
    matrix.setflags(write=False)
    return matrix


@dataclass(frozen=True)
class PhysicsProfile:
    """The parameters of the profile; :meth:`speed` computes it.

    Attributes:
        lateral: Largest sideways acceleration, ``speed**2 x curvature``.
        accel: Acceleration: ``speed**2`` grows by at most ``2 x accel`` per metre.
        brake: Braking: ``speed**2`` falls by at most ``2 x brake`` per metre.
        top: Top speed.
        behind: Smoothing width of the curvature behind a point, in road points.
        ahead: Smoothing width of the curvature ahead of a point, in road points.
    """

    lateral: float
    accel: float
    brake: float
    top: float
    behind: float
    ahead: float

    def speed(self, kappa: NDArray[np.float64], s: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the profile's speed at every road point.

        Args:
            kappa: Signed curvature at every point (1/m). One road, or one road
                per row of a 2-D array.
            s: Distance of every point from the start of its road (m), same shape.
        """
        n = kappa.shape[-1]
        if n == 0:
            return np.zeros(kappa.shape)
        curvature = np.abs(kappa) @ smoothing_matrix(n, self.behind, self.ahead).T
        # Work with speed**2: accelerating and braking add or remove a fixed amount per metre.
        limit = np.minimum(self.top**2, self.lateral / np.maximum(curvature, 1e-9))
        # Forward: the car reaches a point no faster than by accelerating from rest
        # at the start, or from any earlier point at that point's limit. A running
        # minimum gives the slowest of those (``s`` is 0 at the first point).
        slack = np.minimum(0.0, np.minimum.accumulate(limit - 2 * self.accel * s, axis=-1))
        forward = 2 * self.accel * s + slack
        # Backward: brake in time for every later point, the same way in reverse.
        later = (forward + 2 * self.brake * s)[..., ::-1]
        backward = np.minimum.accumulate(later, axis=-1)[..., ::-1] - 2 * self.brake * s
        return np.sqrt(np.maximum(backward, 0.0))

    def fitted(
        self,
        kappas: Sequence[NDArray[np.float64]],
        lengths: Sequence[NDArray[np.float64]],
        samples: Sequence[tuple[NDArray[np.int64], NDArray[np.float64]]],
        max_evaluations: int,
        step: float = 0.1,
    ) -> PhysicsProfile:
        """Return the profile that best fits the speed samples, starting from this one.

        Least squares, by Nelder-Mead on the logarithms of the parameters (they
        are all positive). The result never fits the samples worse than ``self``.

        Args:
            kappas: Signed curvature of every road (1/m).
            lengths: Distance of every road point from the start (m), per road.
            samples: Per road, the road point and the speed of every sample.
            max_evaluations: Budget of profile evaluations for the search.
            step: Size of the first search steps, on the logarithms (0.1 is about 10 %).
        """
        # One 2-D block per road length, so every evaluation is a few array operations.
        blocks: dict[int, list[int]] = {}
        for r, (kappa, (at, _)) in enumerate(zip(kappas, samples, strict=True)):
            if len(at):
                blocks.setdefault(len(kappa), []).append(r)
        if not blocks:
            return self
        stacked = []
        for roads in blocks.values():
            rows = np.concatenate([np.full(len(samples[r][0]), i) for i, r in enumerate(roads)])
            stacked.append(
                (
                    np.vstack([kappas[r] for r in roads]),
                    np.vstack([lengths[r] for r in roads]),
                    rows,
                    np.concatenate([samples[r][0] for r in roads]),
                    np.concatenate([samples[r][1] for r in roads]),
                )
            )

        def squared_error(log_params: NDArray[np.float64]) -> float:
            profile = PhysicsProfile(*np.exp(log_params))
            total = 0.0
            for kappa, s, rows, at, speed in stacked:
                total += float(np.sum((profile.speed(kappa, s)[rows, at] - speed) ** 2))
            return total if np.isfinite(total) else np.inf

        start = np.log(astuple(self))
        best = nelder_mead(squared_error, start, step, max_evaluations)
        if np.array_equal(best, start):
            return self  # exp(log(x)) is not always exactly x
        return PhysicsProfile(*(float(v) for v in np.exp(best)))


#: The profile fitted on all SensoDat ``campaign_11_frenetic`` trajectories
#: (``experiments/path7_physics_speed.py``). :class:`~sdc_minimizer.speed_model.SpeedModel`
#: refits it from these values in ``Initialize``.
SENSODAT_PROFILE = PhysicsProfile(
    lateral=0.112, accel=0.053, brake=0.0652, top=2.65, behind=21.6, ahead=3.35
)


def nelder_mead(
    f: Callable[[NDArray[np.float64]], float],
    x0: NDArray[np.float64],
    step: float,
    max_evaluations: int,
    tolerance: float = 1e-7,
) -> NDArray[np.float64]:
    """Minimize ``f`` from ``x0`` with the Nelder-Mead simplex method; return the best point.

    The standard method (reflect, expand, contract, shrink), with a starting
    simplex of ``x0`` and one step along each axis. It stops after
    ``max_evaluations`` calls of ``f``, or when the simplex values agree to a
    relative ``tolerance``. It never returns a point worse than ``x0``.
    """
    m = len(x0)
    simplex = [np.asarray(x0, dtype=np.float64)]
    simplex += [simplex[0] + step * np.eye(m)[i] for i in range(m)]
    values = [f(x) for x in simplex]
    evaluations = m + 1
    while evaluations < max_evaluations:
        order = np.argsort(values, kind="stable")
        simplex = [simplex[i] for i in order]
        values = [values[i] for i in order]
        if values[-1] - values[0] <= tolerance * abs(values[0]):
            break
        centroid = np.mean(simplex[:-1], axis=0)
        reflected = centroid + (centroid - simplex[-1])
        f_reflected = f(reflected)
        evaluations += 1
        if f_reflected < values[0]:
            expanded = centroid + 2 * (centroid - simplex[-1])
            f_expanded = f(expanded)
            evaluations += 1
            if f_expanded < f_reflected:
                simplex[-1], values[-1] = expanded, f_expanded
            else:
                simplex[-1], values[-1] = reflected, f_reflected
        elif f_reflected < values[-2]:
            simplex[-1], values[-1] = reflected, f_reflected
        else:
            towards = reflected if f_reflected < values[-1] else simplex[-1]
            contracted = centroid + 0.5 * (towards - centroid)
            f_contracted = f(contracted)
            evaluations += 1
            if f_contracted < min(f_reflected, values[-1]):
                simplex[-1], values[-1] = contracted, f_contracted
            else:  # shrink towards the best point
                for i in range(1, m + 1):
                    simplex[i] = simplex[0] + 0.5 * (simplex[i] - simplex[0])
                    values[i] = f(simplex[i])
                evaluations += m
    return simplex[int(np.argmin(values))]
