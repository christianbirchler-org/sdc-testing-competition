"""Runtime configuration: one place for every setting and its default.

Settings come from environment variables (handy in Docker) and can be
overridden by command-line flags (handy locally). Precedence, highest first:
CLI flag > environment variable > default below.

======================  =====================  ==========================
Environment variable    CLI flag (``serve``)   Default
======================  =====================  ==========================
``SDC_STRATEGY``        ``--strategy``         ``conv_stack``
``SDC_PORT``            ``--port``             ``50051``
``SDC_HOST``            ``--host``             ``[::]`` (all interfaces)
``SDC_OOB_THRESHOLD``   ``--oob-threshold``    ``0.5``
``SDC_SEED``            ``--seed``             unset (non-deterministic)
``SDC_LOG_LEVEL``       ``--log-level``        ``INFO``
``SDC_MAX_WORKERS``     (none)                 ``4``
======================  =====================  ==========================
"""

from __future__ import annotations

import dataclasses
import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

#: The name our tool reports through the ``Name`` RPC: it finds the curve where
#: the car leaves its lane, so the test can be cut there. The Python package
#: keeps its working name, ``sdc_minimizer``. The image is ``curvecut`` (Docker
#: names are lower case).
TOOL_NAME = "CurveCut"

#: The competition evaluator connects to this port.
DEFAULT_PORT = 50051

#: Strategy used when nothing else is configured: our best one. See
#: ``strategies/__init__.py``. ``tool/Dockerfile`` and the ``Makefile`` repeat it.
DEFAULT_STRATEGY = "conv_stack"

#: Fraction of the car's area that must be outside the lane to count as OOB.
#: The organizers use 0.5 but said they may also try smaller values.
DEFAULT_OOB_THRESHOLD = 0.5

_LOG_LEVELS = ("CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG")


class ConfigError(ValueError):
    """Raised when a setting has an invalid value."""


@dataclass(frozen=True)
class Settings:
    """All runtime settings of the tool.

    Attributes:
        strategy: Registry name of the prediction strategy to use.
        port: TCP port the gRPC server listens on (0 picks a free port).
        host: Interface to bind; ``[::]`` means all IPv4 and IPv6 interfaces.
        oob_threshold: Out-of-bounds threshold in (0, 1], used by strategies that
            derive training labels from recorded trajectories.
        seed: Seed for randomized strategies; ``None`` means non-deterministic.
        log_level: Standard ``logging`` level name.
        max_workers: Size of the gRPC thread pool.
    """

    strategy: str = DEFAULT_STRATEGY
    port: int = DEFAULT_PORT
    host: str = "[::]"
    oob_threshold: float = DEFAULT_OOB_THRESHOLD
    seed: int | None = None
    log_level: str = "INFO"
    max_workers: int = 4

    def __post_init__(self) -> None:
        # Validate eagerly so a typo fails at start-up, not halfway through an evaluation.
        if not 0 <= self.port <= 65535:
            raise ConfigError(f"port must be in [0, 65535], got {self.port}")
        if not 0.0 < self.oob_threshold <= 1.0:
            raise ConfigError(f"oob_threshold must be in (0, 1], got {self.oob_threshold}")
        if self.log_level.upper() not in _LOG_LEVELS:
            raise ConfigError(f"log_level must be one of {_LOG_LEVELS}, got {self.log_level!r}")
        if self.max_workers < 1:
            raise ConfigError(f"max_workers must be >= 1, got {self.max_workers}")
        object.__setattr__(self, "log_level", self.log_level.upper())

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Settings:
        """Build settings from ``SDC_*`` environment variables, falling back to defaults."""
        env = os.environ if environ is None else environ
        values: dict[str, Any] = {}
        parsers: dict[str, tuple[str, type]] = {
            "SDC_STRATEGY": ("strategy", str),
            "SDC_PORT": ("port", int),
            "SDC_HOST": ("host", str),
            "SDC_OOB_THRESHOLD": ("oob_threshold", float),
            "SDC_SEED": ("seed", int),
            "SDC_LOG_LEVEL": ("log_level", str),
            "SDC_MAX_WORKERS": ("max_workers", int),
        }
        for variable, (field, parse) in parsers.items():
            raw = env.get(variable, "").strip()
            if not raw:
                continue
            try:
                values[field] = parse(raw)
            except ValueError as error:
                raise ConfigError(f"{variable}={raw!r} is not a valid {parse.__name__}") from error
        return cls(**values)

    def with_overrides(self, **overrides: Any) -> Settings:
        """Return a copy with the given fields replaced; ``None`` values are ignored.

        This lets CLI flags that were not given (``None``) keep the env/default value.
        """
        return dataclasses.replace(self, **{k: v for k, v in overrides.items() if v is not None})


def configure_logging(level: str = "INFO") -> None:
    """Set up readable, timestamped log lines on stderr for the whole process."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
