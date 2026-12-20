"""The interface every prediction strategy implements.

A strategy answers one question: *given a road, at which road point will the
car first leave its lane?* It returns that index, or ``-1`` for "the test passes".

Lifecycle, driven by the gRPC server (or by the local evaluation harness):

1. ``__init__(settings)``: cheap set-up, no training.
2. ``fit(executions)``: optional learning from already executed tests. It is
   called by ``Initialize``, which the evaluator **may never call**, so
   ``predict`` must work without it (fall back to sensible defaults).
3. ``predict(road)``: called once per ``Minimize`` request.

See ``docs/adding-a-strategy.md`` for a walkthrough.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import ClassVar

from sdc_minimizer.config import Settings
from sdc_minimizer.domain import Road, TestExecution
from sdc_minimizer.geometry import NO_OOB

logger = logging.getLogger(__name__)


class Strategy(ABC):
    """Base class for all strategies.

    Subclasses must set the class attributes ``name`` (the registry key, used
    with ``SDC_STRATEGY``) and ``description`` (one line shown by
    ``python -m sdc_minimizer strategies``), and implement :meth:`predict`.
    """

    name: ClassVar[str]
    description: ClassVar[str]

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings if settings is not None else Settings()

    def fit(self, executions: Sequence[TestExecution]) -> None:  # noqa: B027 - optional hook
        """Learn from already executed tests. The default learns nothing.

        Args:
            executions: Roads with the recorded trajectory of the car. Use
                ``geometry.first_oob_road_index`` to get the official label of each.
        """

    @abstractmethod
    def predict(self, road: Road) -> int:
        """Return the index of the road point nearest to the first OOB, or ``-1``.

        The server clamps out-of-range answers and turns exceptions into ``-1``,
        but a strategy should return a value in ``[-1, len(road) - 1]`` itself.
        """

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"


def sanitize_prediction(value: object, n_points: int, test_id: str = "?") -> int:
    """Turn whatever a strategy returned into a valid answer.

    Returns ``-1`` for an empty road or a non-integer value, and clamps integers
    into ``[-1, n_points - 1]`` (logging a warning), so the evaluator never
    receives an index that does not exist. Used by the server and the local
    evaluation harness alike, so both score exactly what would be sent.
    """
    if n_points == 0:
        return NO_OOB
    if isinstance(value, bool) or not hasattr(value, "__index__"):
        logger.warning("test %s: strategy returned non-integer %r; answering -1", test_id, value)
        return NO_OOB
    index = int(value)  # accepts numpy integers too
    clamped = min(max(index, NO_OOB), n_points - 1)
    if clamped != index:
        logger.warning("test %s: index %d out of range, clamped to %d", test_id, index, clamped)
    return clamped
