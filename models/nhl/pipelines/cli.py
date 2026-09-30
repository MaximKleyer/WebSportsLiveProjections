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
from pipelines import backtest_report, backtest_run
from sports.nhl import ingest as nhl_ingest
from sports.nhl import verify as nhl_verify
from sports.nhl import xg as nhl_xg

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


@app.command()
def xg(ctx: typer.Context) -> None:
    """Fit walk-forward xG models, score every shot, and report held-out log loss vs a distance-only baseline."""
    config: Config = ctx.obj
    version = model_version(config)
    spec = nhl_xg.XgSpec.from_config(config)
    with closing(_migrated_db(config)) as conn:
        result = nhl_xg.run(conn, spec, model_version=version, n_bins=config["xg.calibration_bins"])
    if not result.evaluations:
        typer.echo("no season has an earlier season to train on; ingest at least two seasons", err=True)
        raise typer.Exit(1)
    outputs = config.path("paths.outputs")
    outputs.mkdir(parents=True, exist_ok=True)
    (outputs / "xg_report.md").write_text(nhl_xg.report_markdown(result, version), encoding="utf-8")
    (outputs / "xg_calibration.svg").write_text(nhl_xg.calibration_svg(result), encoding="utf-8")
    for e in result.evaluations:
        typer.echo(
            f"{nhl_xg.season_label(e.season)}  shots {e.shots:>7,}  log loss {e.log_loss:.4f}"
            f"  distance-only {e.baseline_log_loss:.4f}  ECE {e.ece:.2%}"
        )
    typer.echo(f"acceptance: {'PASS' if nhl_xg.passed(result) else 'FAIL'}; report and plot in {outputs}")
    if not nhl_xg.passed(result):
        raise typer.Exit(1)


@app.command()
def backtest(ctx: typer.Context, season: Seasons = None) -> None:
    """Walk-forward predictions for every finished game; stored when the model version is a clean commit."""
    config: Config = ctx.obj
    version = model_version(config)
    with closing(_migrated_db(config)) as conn:
        finished = [row[0] for row in conn.execute(
            "SELECT DISTINCT season FROM games WHERE home_score IS NOT NULL ORDER BY season")]
        unknown = sorted(set(season or []) - set(finished))
        if unknown:
            raise typer.BadParameter(f"no finished games in seasons {unknown}", param_hint="--season")
        result = backtest_run.run(conn, config, sorted(season or finished), version)
    stored = "predictions stored" if result.stored else "nothing stored: the working tree has uncommitted changes or no git"
    typer.echo(f"model_version {version} ({stored})")
    for s in result.summaries:
        typer.echo(
            f"{nhl_xg.season_label(s.season)}  games {s.games:>5}  log loss {s.log_loss:.4f}  accuracy {s.accuracy:.1%}"
            f"  total goals predicted {s.mean_predicted_total:.2f} vs actual {s.mean_actual_total:.2f}"
        )
    if result.actual_starters:
        typer.echo(f"mild leakage: {result.actual_starters:,} games used the goalie who did start (none was on record before)")


@app.command()
def report(
    ctx: typer.Context,
    rerun: Annotated[bool, typer.Option("--rerun", help="Backtest again even if this model_version is stored.")] = False,
) -> None:
    """Score the backtest against its baselines: no starters, ratings only, goals only, always home."""
    config: Config = ctx.obj
    with closing(_migrated_db(config)) as conn:
        try:
            result = backtest_report.run(conn, config, rerun=rerun)
        except backtest_report.NothingToScore as error:
            typer.echo(f"{error}; run `nhl ingest` and `nhl xg` first", err=True)
            raise typer.Exit(1) from error
    outputs = config.path("paths.outputs")
    outputs.mkdir(parents=True, exist_ok=True)
    (outputs / "backtest_report.md").write_text(backtest_report.report_markdown(result), encoding="utf-8")
    (outputs / "backtest_calibration.svg").write_text(backtest_report.calibration_svg(result), encoding="utf-8")
    for name in result.versions:
        source = "backtested now" if name in result.backtested else "read from stored predictions"
        typer.echo(f"{name}: model_version {result.versions[name]}, {source}")
    for name, s in result.comparison.pooled.items():
        typer.echo(
            f"{name:<16} games {s.games:>5,}  log loss {s.log_loss:.4f}  Brier {s.brier:.4f}  accuracy {s.accuracy:.1%}"
            f"  ECE {s.ece:.2%}  totals MAE {s.totals_mae:.3f}"
        )
    pooled = result.comparison.pooled
    typer.echo(
        f"log loss vs ratings only: {pooled[backtest_report.MODEL].log_loss:.4f} vs"
        f" {pooled[backtest_report.RATINGS_ONLY].log_loss:.4f};"
        f" pooled ECE {pooled[backtest_report.MODEL].ece:.2%} (target {result.ece_target:.0%}):"
        f" {'PASS' if backtest_report.beats_baselines(result) and backtest_report.calibrated(result) else 'FAIL'}"
    )
    if result.actual_starter_games:
        typer.echo(f"mild leakage: {result.actual_starter_games:,} scored games used the goalie who did start")
    typer.echo(f"report and plot in {outputs}")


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
