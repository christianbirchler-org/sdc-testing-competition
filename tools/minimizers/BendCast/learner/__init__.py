"""BendCast predicts a first departure index for simulated regression tests."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from .features import cold_start, make_features
from .geometry import first_departure, make_route, points
from .survival import Network, observation, train

__all__ = ["BendCast", "FitReport", "Forecast"]

Coordinates = Sequence[tuple[float, float]] | np.ndarray


@dataclass(frozen=True, slots=True)
class FitReport:
    seen: int = 0
    used: int = 0
    departures: int = 0
    flag_disagreements: int = 0
    mode: str = "geometric"


@dataclass(frozen=True, slots=True)
class Forecast:
    """Risk blends any departure with local support. It is not a probability."""

    index: int
    candidate: int
    risk: float | None
    mode: str


class BendCast:
    """Learns from an initialization stream, then requires only road coordinates."""

    def __init__(self, *, seed: int = 2027, threshold: float = 0.38):
        if not 0 < threshold < 1:
            raise ValueError("threshold must be strictly between zero and one")
        self.seed = seed
        self.threshold = threshold
        self._network: Network | None = None
        self.report = FitReport()

    def fit(
        self, executions: Iterable[tuple[Coordinates, Coordinates, bool]]
    ) -> BendCast:
        # Deterministic reservoir over complete executions. These are temporary
        # inputs only. Never cache predictions under road or test identifiers.
        reservoir = []
        capacity = 1536
        seen = eligible = 0
        rng = np.random.default_rng(self.seed)
        for road, trace, failed in executions:
            seen += 1
            r, t = points(road), points(trace)
            if len(t) == 0 or len(r) < 2:
                continue
            # Scale the record cap down for unusually dense traces. Keep
            # complete executions so that late departures remain observable.
            limit = max(1, (64 << 20) // (r.nbytes + t.nbytes))
            if limit < capacity:
                capacity = limit
                if len(reservoir) > capacity:
                    rng.shuffle(reservoir)
                    del reservoir[capacity:]
            eligible += 1
            if len(reservoir) < capacity:
                reservoir.append((r.copy(), t.copy(), bool(failed)))
            else:
                slot = int(rng.integers(eligible))
                if slot < len(reservoir):
                    reservoir[slot] = (r.copy(), t.copy(), bool(failed))

        rows = []
        departures = disagreements = stations = 0
        if len(reservoir) > 256:
            rng.shuffle(reservoir)
        for road, trace, failed in reservoir:
            route = make_route(road)
            if route is None:
                continue
            index, tick = first_departure(route.points, trace)
            record = observation(route, trace, index, tick)
            rows.append(record)
            stations += len(record.x)
            departures += int(index >= 0)
            disagreements += int((index >= 0) != failed)
            if stations >= 120_000:
                break
        del reservoir

        # A one-class or very small stream cannot identify both outcomes.
        learned = len(rows) >= 32 and min(departures, len(rows) - departures) >= 4
        network = train(rows, self.seed) if learned else None
        self._network = network
        self.report = FitReport(
            seen,
            len(rows),
            departures,
            disagreements,
            "learned" if learned else "geometric",
        )
        return self

    def explain(self, road: Coordinates) -> Forecast:
        route = make_route(road)
        if route is None:
            return Forecast(-1, -1, None, "degenerate")
        grid, x = make_features(route)
        model = self._network
        if model is None:
            idx, strength = cold_start(route, grid)
            candidate = int(route.source[np.argmin(np.abs(route.station - grid[idx]))])
            return Forecast(
                candidate if strength >= 1.7 else -1, candidate, None, "geometric"
            )

        hazards = model.hazard(x).astype(np.float64).sum(axis=1).clip(0.0, 1.0)
        survival = np.cumprod(1.0 - hazards)
        mass = hazards * np.r_[1.0, survival[:-1]]
        # Select a locally supported first event. A single noisy maximum in
        # the conditional hazard late in the route can be very misleading.
        smoothed = np.convolve(mass, [0.15, 0.2, 0.3, 0.2, 0.15], mode="same")
        peak = int(smoothed.argmax())
        # Quadratic interpolation avoids snapping a continuous peak to the
        # coarser model grid before looking up an original road vertex.
        position = grid[peak]
        if 0 < peak < len(grid) - 1:
            left, middle, right = smoothed[peak - 1 : peak + 2]
            curvature = 2 * middle - left - right
            if curvature > 1e-12:
                position += grid[1] * 0.5 * (right - left) / curvature
        candidate = int(route.source[np.argmin(np.abs(route.station - position))])
        # A route with many weak, remote peaks can have a high cumulative
        # risk but no defensible cutoff. Include support for the chosen bend.
        local = mass[max(0, peak - 2) : peak + 3].sum()
        risk = float(0.5 * (1.0 - survival[-1] + local))
        return Forecast(
            candidate if risk >= self.threshold else -1, candidate, risk, "learned"
        )

    def predict(self, road: Coordinates) -> int:
        """Return a zero-based index in the original road or -1 for no departure."""
        return self.explain(road).index
