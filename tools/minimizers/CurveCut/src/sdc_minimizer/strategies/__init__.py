"""Strategy registry: maps the name used in ``SDC_STRATEGY`` to a class.

To add a strategy: write a ``Strategy`` subclass in a new module of this
package, import it below and add it to ``_REGISTERED``. That is all; the CLI,
the gRPC server and the evaluation harness find it by its ``name``.
"""

from __future__ import annotations

from sdc_minimizer.config import Settings
from sdc_minimizer.strategies.base import Strategy
from sdc_minimizer.strategies.conv_hazard import ConvHazard
from sdc_minimizer.strategies.conv_stack import ConvStack
from sdc_minimizer.strategies.curve_danger import CurveDanger
from sdc_minimizer.strategies.max_curvature import MaxCurvature
from sdc_minimizer.strategies.never_fails import NeverFails
from sdc_minimizer.strategies.random_point import RandomPoint
from sdc_minimizer.strategies.speed_hazard import SpeedHazard

_REGISTERED: tuple[type[Strategy], ...] = (
    NeverFails,
    RandomPoint,
    MaxCurvature,
    CurveDanger,
    SpeedHazard,
    ConvHazard,
    ConvStack,
)

#: Registry of all strategies, keyed by their ``name``.
STRATEGIES: dict[str, type[Strategy]] = {cls.name: cls for cls in _REGISTERED}


class UnknownStrategyError(ValueError):
    """Raised when a strategy name is not in the registry."""


def available_strategies() -> list[str]:
    """Return the names of all registered strategies, sorted."""
    return sorted(STRATEGIES)


def create_strategy(name: str, settings: Settings | None = None) -> Strategy:
    """Instantiate the strategy registered under ``name``.

    Raises:
        UnknownStrategyError: If no strategy has that name.
    """
    try:
        cls = STRATEGIES[name]
    except KeyError:
        choices = ", ".join(available_strategies())
        raise UnknownStrategyError(f"unknown strategy {name!r}; choose one of: {choices}") from None
    return cls(settings)


__all__ = [
    "STRATEGIES",
    "Strategy",
    "UnknownStrategyError",
    "available_strategies",
    "create_strategy",
]
