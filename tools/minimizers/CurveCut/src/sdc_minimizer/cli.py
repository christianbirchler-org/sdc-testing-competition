"""Command-line interface: ``python -m sdc_minimizer --help``."""

from __future__ import annotations

import sys

import click

from sdc_minimizer import __version__
from sdc_minimizer.config import (
    DEFAULT_STRATEGY,
    TOOL_NAME,
    ConfigError,
    Settings,
    configure_logging,
)
from sdc_minimizer.strategies import STRATEGIES, available_strategies

_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


def _settings(**overrides: object) -> Settings:
    """Merge environment settings with the CLI flags that were actually given."""
    try:
        return Settings.from_env().with_overrides(**overrides)
    except ConfigError as error:
        raise click.UsageError(str(error)) from error


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name=TOOL_NAME)
def main() -> None:
    r"""Predict where a self-driving car first leaves its lane (SDC Testing Competition 2027).

    \b
    Typical use:
      python -m sdc_minimizer serve                 # start the gRPC server on port 50051
      python -m sdc_minimizer strategies            # list the available strategies
      python -m sdc_minimizer selfcheck             # quick end-to-end check, no dataset needed

    Every option can also be set through an SDC_* environment variable
    (see `serve --help`). Flags win over environment variables.
    """


@main.command()
@click.option("--port", type=int, help="Port to listen on.  [env: SDC_PORT; default: 50051]")
@click.option("--host", help="Interface to bind.  [env: SDC_HOST; default: [::] (all)]")
@click.option(
    "--strategy",
    type=click.Choice(available_strategies()),
    help=f"Prediction strategy.  [env: SDC_STRATEGY; default: {DEFAULT_STRATEGY}]",
)
@click.option(
    "--oob-threshold",
    type=click.FloatRange(0.0, 1.0, min_open=True),
    help="Share of the car outside the lane that counts as OOB.  "
    "[env: SDC_OOB_THRESHOLD; default: 0.5]",
)
@click.option("--seed", type=int, help="Seed for random strategies.  [env: SDC_SEED]")
@click.option(
    "--log-level",
    type=click.Choice(_LOG_LEVELS, case_sensitive=False),
    help="Logging verbosity; DEBUG logs every Minimize call.  [env: SDC_LOG_LEVEL; default: INFO]",
)
def serve(
    port: int | None,
    host: str | None,
    strategy: str | None,
    oob_threshold: float | None,
    seed: int | None,
    log_level: str | None,
) -> None:
    """Start the gRPC server that the competition evaluator talks to."""
    settings = _settings(
        port=port,
        host=host,
        strategy=strategy,
        oob_threshold=oob_threshold,
        seed=seed,
        log_level=log_level,
    )
    configure_logging(settings.log_level)
    # Imported here so `--help` and `strategies` stay fast and do not load gRPC.
    from sdc_minimizer.server import serve as run_server

    run_server(settings)


@main.command()
def strategies() -> None:
    """List the available strategies (select one with --strategy or SDC_STRATEGY)."""
    default = Settings.from_env().strategy
    for name in available_strategies():
        marker = "*" if name == default else " "
        click.echo(f"{marker} {name:<16} {STRATEGIES[name].description}")
    click.echo("\n* = currently selected (SDC_STRATEGY or the default)")


@main.command()
@click.option(
    "--target",
    metavar="HOST:PORT",
    help="Check a running server (e.g. localhost:50051). "
    "Without it, a temporary in-process server is started.",
)
@click.option(
    "--strategy", type=click.Choice(available_strategies()), help="Strategy (in-process)."
)
def selfcheck(target: str | None, strategy: str | None) -> None:
    """Call Name, Initialize and Minimize with synthetic roads and verify the answers."""
    settings = _settings(strategy=strategy)
    configure_logging("WARNING")
    from sdc_minimizer.selfcheck import selfcheck as run_selfcheck

    if run_selfcheck(settings, target):
        click.echo("All checks passed.")
    else:
        click.echo("Some checks FAILED.", err=True)
        sys.exit(1)
