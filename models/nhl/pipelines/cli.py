"""The `nhl` command-line interface."""

import logging
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import typer

from core.config import PROJECT_ROOT, Config, load_config, model_version
from core.data import db
from core.data.http import CachedJsonClient, HttpSettings, RawCache
from sports.nhl import ingest as nhl_ingest
from sports.nhl import verify as nhl_verify

DEFAULT_CONFIG = PROJECT_ROOT / "config" / "nhl.yaml"

Seasons = Annotated[
    list[int] | None,
    typer.Option(
        "--season",
        "-s",
        help="NHL season id such as 20232024; repeatable. Default: ingest.first_season through the current season.",
    ),
]

app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.callback()
def main(
    ctx: typer.Context,
    config: Annotated[
        Path,
        typer.Option("--config", "-c", exists=True, dir_okay=False, help="Model config file."),
    ] = DEFAULT_CONFIG,
) -> None:
    """NHL game and season projections, market edges and CLV tracking."""
    ctx.obj = load_config(config)


@app.command()
def migrate(ctx: typer.Context) -> None:
    """Create the database, or apply any pending migrations to it."""
    config: Config = ctx.obj
    path = config.path("paths.db")
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(db.connect(path)) as conn:
        applied = db.migrate(conn)
    for migration in applied:
        typer.echo(f"applied {migration.filename}")
    typer.echo(f"database up to date: {path}")


@app.command("model-version")
def show_model_version(ctx: typer.Context) -> None:
    """Print the model_version stamped on predictions: git short hash + config digest."""
    typer.echo(model_version(ctx.obj))


@app.command()
def ingest(ctx: typer.Context, season: Seasons = None) -> None:
    """Load schedules, results, boxscores, play-by-play and goalies; raw JSON is cached."""
    config: Config = ctx.obj
    _log_progress()
    failures = 0
    with _nhl_api(config) as api, closing(_migrated_db(config)) as conn:
        current = max(api.seasons())
        for season_id in _seasons(api, config, season):
            result = nhl_ingest.ingest_season(
                conn,
                api,
                season_id,
                game_types=config["ingest.game_types"],
                settled=season_id < current,
                workers=config["ingest.workers"],
                progress_every=config["ingest.progress_every"],
            )
            typer.echo(
                f"{season_id}: {result.scheduled} games, {result.finished} finished loaded, "
                f"{len(result.pruned)} unscheduled removed, {len(result.failed)} failed"
            )
            if result.kept_unscheduled:
                typer.echo(f"  no longer scheduled but referenced, kept: {result.kept_unscheduled}")
            for game_id, error in sorted(result.failed.items()):
                typer.echo(f"  failed {game_id}: {error}", err=True)
            failures += len(result.failed)
    if failures:
        raise typer.Exit(1)


@app.command()
def verify(ctx: typer.Context, season: Seasons = None) -> None:
    """Check ingested games against the official schedule and the boxscores (Phase 1 acceptance)."""
    config: Config = ctx.obj
    with _nhl_api(config) as api, closing(_migrated_db(config)) as conn:
        current = max(api.seasons())
        checks = [
            check
            for season_id in _seasons(api, config, season)
            for check in nhl_verify.verify_season(
                conn,
                api,
                season_id,
                game_types=config["ingest.game_types"],
                settled=season_id < current,
                series_best_of=config["playoffs.series_best_of"],
            )
        ]
    for check in checks:
        status = "PASS" if check.passed else ("FAIL" if check.acceptance else "WARN")
        typer.echo(f"{check.season}  {status}  {check.name:<34} {check.detail}")
    failed = [check for check in checks if check.acceptance and not check.passed]
    typer.echo(f"acceptance: {len(failed)} of {sum(check.acceptance for check in checks)} checks failed")
    if failed:
        raise typer.Exit(1)


def _log_progress() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per request is noise


@contextmanager
def _nhl_api(config: Config) -> Iterator[nhl_ingest.NhlApi]:
    cache = RawCache(config.path("paths.raw_cache"))
    with CachedJsonClient(cache, HttpSettings(**config["ingest.http"])) as client:
        today = datetime.now(timezone.utc).date()
        yield nhl_ingest.NhlApi(client, config["ingest.web_api"], config["ingest.stats_api"], today)


def _migrated_db(config: Config) -> sqlite3.Connection:
    path = config.path("paths.db")
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = db.connect(path)
    db.migrate(conn)
    return conn


def _seasons(api: nhl_ingest.NhlApi, config: Config, requested: list[int] | None) -> list[int]:
    if not requested:
        return nhl_ingest.seasons_from(api, config["ingest.first_season"])
    unknown = sorted(set(requested) - set(api.seasons()))
    if unknown:
        raise typer.BadParameter(f"unknown NHL seasons: {unknown}", param_hint="--season")
    return sorted(requested)
