"""Small two-sided first-event model with training-only motion supervision."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import make_features
from .geometry import Route, motion_targets


@dataclass(frozen=True, slots=True)
class Observation:
    x: np.ndarray
    event: np.ndarray
    exposure: np.ndarray
    motion: np.ndarray


def observation(route: Route, trace: np.ndarray, vertex: int, tick: int) -> Observation:
    grid, x = make_features(route)
    event = np.zeros((len(grid), 2))
    exposure = np.ones(len(grid))
    if vertex >= 0:
        # Spread only the observed first event to cover discretization error.
        # Removing an equal amount of exposure prevents later road stations
        # from being mislabeled as safe negatives on a terminated execution.
        center = route.station[vertex]
        exposure_distance = (grid - center) / max(2.5, 0.5 * grid[1])
        mass = np.exp(-0.5 * exposure_distance**2)
        mass /= mass.sum()
        exposure -= np.cumsum(mass) - mass
        rel = trace[tick] - route.points[vertex]
        u = route.tangent[vertex]
        side = int(2.5 + rel[1] * u[0] - rel[0] * u[1] < 0.0)
        event[:, side] = mass
        trace = trace[: tick + 1]
    keep = exposure >= 0.01
    motion = motion_targets(route, trace, grid)
    return Observation(
        x[keep],
        event[keep].astype(np.float32),
        exposure[keep].astype(np.float32),
        motion[keep].astype(np.float32),
    )


@dataclass(frozen=True, slots=True)
class Network:
    shift: np.ndarray
    scale: np.ndarray
    hidden: np.ndarray
    bias: np.ndarray
    output: np.ndarray
    intercept: np.ndarray

    def hazard(self, features: np.ndarray) -> np.ndarray:
        inputs = (features - self.shift) / self.scale
        hidden = np.tanh(inputs @ self.hidden + self.bias)
        logits = hidden @ self.output + self.intercept
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))


def train(rows: list[Observation], seed: int) -> Network:
    """Optimize a discrete hazard head and four auxiliary regression targets.

    The auxiliary traces enter the loss only. They never enter the forward
    pass and their output weights are dropped before serving the network.
    """
    x = np.concatenate([r.x for r in rows])
    y = np.concatenate([r.event for r in rows])
    w = np.concatenate([r.exposure for r in rows])
    aux = np.concatenate([r.motion for r in rows])
    shift = x.mean(axis=0)
    scale = np.maximum(0.08, x.std(axis=0))
    x = np.ascontiguousarray((x - shift) / scale)
    rng = np.random.default_rng(seed)
    width = 64
    hidden = rng.normal(size=(x.shape[1], width)).astype(np.float32) * (
        0.75 / x.shape[1] ** 0.5
    )
    bias = np.zeros(width, dtype=np.float32)
    head = rng.normal(size=(width, 6)).astype(np.float32) * (0.35 / width**0.5)
    intercept = np.zeros(6, dtype=np.float32)
    intercept[:2] = np.log((y.sum(axis=0) + 0.5) / (w.sum() + 1.0))

    # Adam on station minibatches. Average the latter half of the updates
    # because rare departures give a noisy gradient near the end of a pass.
    params = (hidden, bias, head, intercept)
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    totals = [np.zeros_like(p) for p in params]
    steps = samples = 0
    epochs = 18
    batch = min(1024, max(32, len(x) // 10))
    for epoch in range(epochs):
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch):
            ids = order[start : start + batch]
            data = x[ids]
            h = np.tanh(data @ hidden + bias)
            out = h @ head + intercept
            p = 1.0 / (1.0 + np.exp(-np.clip(out[:, :2], -30, 30)))
            # For event mass y and probability of still being at risk w,
            # BCE(p, y / w) weighted by w differentiates to w*p - y.
            event_grad = w[ids, None] * p - y[ids]
            motion_grad = 0.6 * (out[:, 2:] - aux[ids, 1:]) * aux[ids, :1]
            delta = np.column_stack((event_grad, motion_grad))
            dh = (delta @ head.T) * (1.0 - h * h)
            gradients = (data.T @ dh, dh.sum(axis=0), h.T @ delta, delta.sum(axis=0))
            steps += 1
            lr = 0.006 * ((1.0 - 0.999**steps) ** 0.5 / (1.0 - 0.9**steps))
            for j, (param, grad) in enumerate(zip(params, gradients)):
                if j in (0, 2):
                    grad += param * (0.2 * batch / len(x))
                first[j] *= 0.9
                first[j] += 0.1 * grad
                second[j] *= 0.999
                second[j] += 0.001 * grad * grad
                param -= lr * first[j] / (np.sqrt(second[j]) + 1e-7)
                if epoch >= epochs // 2:
                    totals[j] += param
            if epoch >= epochs // 2:
                samples += 1
    hidden, bias, head, intercept = [p / samples for p in totals]
    return Network(shift, scale, hidden, bias, head[:, :2].copy(), intercept[:2].copy())
