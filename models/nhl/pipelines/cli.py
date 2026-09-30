"""The `nhl` command-line interface."""

import logging
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import date as date_type
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated

import typer

from core.betting import lines as market_lines
from core.betting import odds_api
from core.config import PROJECT_ROOT, Config, load_config, model_version
from core.data import db
from core.data.http import CachedJsonClient, HttpSettings, RawCache
from core.game_model import derived
from pipelines import backtest_report, backtest_run, bets_run, daily_run, season_run
from sports.nhl import ingest as nhl_ingest
from sports.nhl import starters as nhl_starters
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
lines_app = typer.Typer(no_args_is_help=True, help="Load market lines: a CSV, or live odds.")
app.add_typer(lines_app, name="lines")
starters_app = typer.Typer(no_args_is_help=True, help="Load announced starting goalies from a CSV.")
app.add_typer(starters_app, name="starters")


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


@lines_app.command("import")
def import_lines(
    ctx: typer.Context,
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="CSV with the market_lines columns.")],
) -> None:
    """Import market lines from a CSV, then mark the closing lines of games that have started."""
    config: Config = ctx.obj
    try:
        quotes = market_lines.read_csv(path)
    except market_lines.LinesError as error:
        typer.echo(f"{path.name}: {error}", err=True)
        raise typer.Exit(1) from error
    with closing(_migrated_db(config)) as conn, db.transaction(conn):
        unknown = sorted({q.game_id for q in quotes} - {row[0] for row in conn.execute("SELECT game_id FROM games")})
        if unknown:
            typer.echo(f"{path.name}: unknown games {unknown[:10]}{' ...' if len(unknown) > 10 else ''}", err=True)
            raise typer.Exit(1)
        market_lines.store(conn, quotes)
        closed = market_lines.mark_closing(conn, db.now_ts())
    typer.echo(f"{len(quotes):,} quotes imported; {closed:,} closing quotes marked")


@lines_app.command("fetch")
def fetch_lines(ctx: typer.Context) -> None:
    """Fetch current odds from The Odds API (needs ODDS_API_KEY), then mark closing lines."""
    config: Config = ctx.obj
    settings = odds_api.OddsApiSettings(
        base_url=config["odds_api.base_url"],
        sport=config["odds_api.sport"],
        regions=config["odds_api.regions"],
        markets=tuple(config["odds_api.markets"]),
        match_window_minutes=config["odds_api.match_window_minutes"],
    )
    cache = RawCache(config.path("paths.raw_cache"))
    try:
        key = odds_api.api_key()
        with CachedJsonClient(cache, HttpSettings(**config["ingest.http"])) as client:
            events = odds_api.fetch(client, settings, key)
    except odds_api.OddsApiError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    with closing(_migrated_db(config)) as conn, db.transaction(conn):
        fetched = odds_api.market_lines(conn, events, settings.match_window_minutes)
        market_lines.store(conn, fetched.lines)
        closed = market_lines.mark_closing(conn, db.now_ts())
    typer.echo(f"{len(events)} events: {len(fetched.lines):,} quotes stored; {closed:,} closing quotes marked")
    for event in fetched.unmatched:
        typer.echo(f"  no game for {event}", err=True)


@starters_app.command("import")
def import_starters(
    ctx: typer.Context,
    path: Annotated[Path, typer.Argument(
        exists=True, dir_okay=False, help="CSV: game_id,side,goalie_id,status,snapshot_ts.")],
) -> None:
    """Import projected and confirmed starters (the NHL publishes none before puck drop)."""
    config: Config = ctx.obj
    with closing(_migrated_db(config)) as conn:
        try:
            announcements = nhl_starters.read_csv(path)
            with db.transaction(conn):
                stored = nhl_starters.store(conn, announcements)
        except nhl_starters.StartersError as error:
            typer.echo(f"{path.name}: {error}", err=True)
            raise typer.Exit(1) from error
    typer.echo(f"{stored} starter announcements imported")


@app.command()
def daily(
    ctx: typer.Context,
    date: Annotated[str | None, typer.Option(
        "--date", "-d", help="Game date YYYY-MM-DD. Default: the date of the next game to start.")] = None,
    starters: Annotated[Path | None, typer.Option(
        "--starters", exists=True, dir_okay=False, help="CSV of announced starters to import first.")] = None,
    lines: Annotated[Path | None, typer.Option(
        "--lines", exists=True, dir_okay=False, help="CSV of market lines to import first.")] = None,
    offline: Annotated[bool, typer.Option(
        "--offline", help="Skip the NHL API and The Odds API: use the database as it is.")] = False,
) -> None:
    """The day's pipeline: pull games, starters and lines; predict; flag bets; write a report."""
    config: Config = ctx.obj
    _log_progress()
    with closing(_migrated_db(config)) as conn:
        day = _day(date) if date else daily_run.next_game_day(conn, db.now_ts())
        try:
            events, note = ([], "offline") if offline else _live_odds(config)
            if offline:
                result = daily_run.run(conn, config, day, clock=db.now_ts, odds_note=note, starters_csv=starters,
                                       lines_csv=lines)
            else:
                with _nhl_api(config) as api:
                    result = daily_run.run(conn, config, day, clock=db.now_ts, api=api, odds_events=events,
                                           odds_note=note, starters_csv=starters, lines_csv=lines)
        except (market_lines.LinesError, nhl_starters.StartersError) as error:
            typer.echo(str(error), err=True)
            raise typer.Exit(1) from error
    paths = daily_run.write(result, config.path("paths.outputs"))
    predicted = [game for game in result.games if game.prediction is not None]
    typer.echo(f"{day}: {len(predicted)} of {len(result.games)} games predicted as of {result.now} (model_version"
               f" {result.model_version}); {len(result.flags.flagged)} bets flagged")
    for game in predicted:
        typer.echo(f"  {game.away} @ {game.home}: home {derived.p_home_win(game.prediction.dist):.1%}"
                   + ("" if game.market_home is None else f" (market {game.market_home:.1%})"))
    typer.echo(f"report in {paths[0]}")


def _live_odds(config: Config) -> tuple[list[dict], str]:
    """The Odds API's current odds, or none (and why) without a key."""
    try:
        key = odds_api.api_key()
    except odds_api.OddsApiError:
        return [], f"{odds_api.API_KEY_VARIABLE} not set"
    settings = odds_api.OddsApiSettings(
        base_url=config["odds_api.base_url"], sport=config["odds_api.sport"], regions=config["odds_api.regions"],
        markets=tuple(config["odds_api.markets"]), match_window_minutes=config["odds_api.match_window_minutes"],
    )
    try:
        with CachedJsonClient(RawCache(config.path("paths.raw_cache")), HttpSettings(**config["ingest.http"])) as client:
            events = odds_api.fetch(client, settings, key)
    except odds_api.OddsApiError as error:
        return [], f"The Odds API failed: {error}"
    return events, f"The Odds API, {len(events)} events"


@app.command()
def bets(
    ctx: typer.Context,
    date: Annotated[list[str], typer.Option("--date", "-d", help="Game date YYYY-MM-DD; repeatable.")],
) -> None:
    """Flag bets on a date's games: their stored predictions against the lines known when they were made."""
    config: Config = ctx.obj
    version = model_version(config)
    with closing(_migrated_db(config)) as conn:
        marks = ", ".join("?" * len(date))
        game_ids = [row[0] for row in conn.execute(
            f"SELECT game_id FROM games WHERE date IN ({marks}) ORDER BY start_ts, game_id", date)]
        result = bets_run.flag(conn, config, game_ids, version)
    typer.echo(f"model_version {version}: {len(result.flagged)} bets on {len(game_ids)} games")
    for bet in result.flagged:
        quote, candidate = bet.candidate.quote, bet.candidate
        line = "" if quote.line is None else f" {quote.line:+g}" if quote.market == "puckline" else f" {quote.line:g}"
        typer.echo(
            f"  {quote.game_id} {quote.market} {quote.side}{line} {quote.price_american:+d} at {quote.book}:"
            f" model {candidate.model_probability:.1%} vs market {candidate.market_probability:.1%},"
            f" edge {candidate.edge:+.1%}, stake {bet.stake:.4g}"
        )
    for game_id, reason in result.skipped.items():
        typer.echo(f"  {game_id}: {reason}")


@app.command()
def settle(ctx: typer.Context) -> None:
    """Grade bets on finished games; record closing prices and CLV."""
    config: Config = ctx.obj
    with closing(_migrated_db(config)) as conn:
        with db.transaction(conn):
            market_lines.mark_closing(conn, db.now_ts())
            changed = bets_run.settle(conn, config)
        totals = bets_run.ledger(conn)
    typer.echo(f"{changed} bets updated; {totals.bets} settled, staked {totals.staked:.4g}, profit {totals.profit:+.4g}")
    if totals.bets:
        clv_text = "no closing lines yet" if totals.mean_clv is None else f"{totals.mean_clv:+.2%} over {totals.with_clv} bets"
        typer.echo(f"ROI {totals.profit / totals.staked:+.2%}; mean CLV {clv_text}")


@app.command()
def simulate(
    ctx: typer.Context,
    date: Annotated[str | None, typer.Option(
        "--date", "-d", help="Play the season out from this date (YYYY-MM-DD), its games included. Default: today.")] = None,
    season: Annotated[int | None, typer.Option(
        "--season", "-s", help="NHL season id such as 20262027. Default: that of the first game from --date on.")] = None,
    sims: Annotated[int | None, typer.Option("--sims", min=1, help="Simulated seasons. Default: season_sim.n_sims.")] = None,
    seed: Annotated[int | None, typer.Option("--seed", help="Random seed. Default: season_sim.seed.")] = None,
    backtest: Annotated[bool, typer.Option(
        "--backtest", help="Instead, check the simulation walk-forward on every complete season.")] = False,
) -> None:
    """Season and playoff odds: play out the rest of the season thousands of times."""
    config: Config = ctx.obj
    if backtest:
        _simulate_backtest(config, sims or config["season_sim.backtest_sims"])
        return
    day = _day(date)
    with closing(_migrated_db(config)) as conn:
        result = season_run.run(conn, config, day, season=season, n_sims=sims, seed=seed)
    outputs = config.path("paths.outputs")
    outputs.mkdir(parents=True, exist_ok=True)
    (outputs / "season_sim.md").write_text(season_run.report_markdown(result), encoding="utf-8")
    result.table.to_csv(outputs / "season_sim.csv", index=False)
    fit = f", fit on {result.scale.checks} moments of earlier seasons" if result.scale.checks else ""
    typer.echo(
        f"{nhl_xg.season_label(result.season)} from {day}: {result.n_sims:,} seasons, {result.played:,} of"
        f" {result.scheduled:,} games played; rating spread x{result.scale.value:.2f}{fit}"
    )
    for row in result.table.sort_values(["conference", "points_mean"], ascending=[True, False]).itertuples(index=False):
        typer.echo(
            f"  {row.conference[:4]} {row.abbrev:<4} {row.points:>4} pts now, {row.points_mean:5.1f} projected"
            f"  playoffs {row.playoffs:6.1%}  Cup {row.series_4:5.1%}"
        )
    typer.echo(f"report in {outputs / 'season_sim.md'}")


def _simulate_backtest(config: Config, n_sims: int) -> None:
    with closing(_migrated_db(config)) as conn:
        result = season_run.backtest(conn, config, n_sims)
    if not result.rows:
        typer.echo("no complete season after the burn-in to check", err=True)
        raise typer.Exit(1)
    outputs = config.path("paths.outputs")
    outputs.mkdir(parents=True, exist_ok=True)
    path = outputs / "season_sim_backtest.md"
    path.write_text(season_run.backtest_markdown(result, model_version(config)), encoding="utf-8")
    for season, scale in result.scales.items():
        typer.echo(f"{nhl_xg.season_label(season)}: scale {scale.value:.2f} fit on {scale.checks} moments of earlier seasons")
    for variant in season_run.UNCERTAINTY_VARIANTS:
        rows = [row for row in result.rows if row.variant == variant]
        teams = sum(row.teams for row in rows)
        typer.echo(
            f"{variant:<9} outside 10-90% {sum(row.outside for row in rows) / teams:6.1%}"
            f"  playoffs Brier {sum(row.brier for row in rows) / teams:.4f}"
            f"  log loss {sum(row.log_loss for row in rows) / teams:.4f}"
        )
    typer.echo(f"report in {path}")


@app.command()
def standings(
    ctx: typer.Context,
    season: Seasons = None,
    date: Annotated[str | None, typer.Option(
        "--date", "-d", help="Standings before this date's games (YYYY-MM-DD). Default: today.")] = None,
    check: Annotated[bool, typer.Option(
        "--check", help="Rebuild each finished season's standings and bracket; compare with NHL.com.")] = False,
) -> None:
    """Standings from results by the NHL tiebreakers; --check is the Phase 7 acceptance check."""
    config: Config = ctx.obj
    if check:
        with _nhl_api(config) as api, closing(_migrated_db(config)) as conn:
            checks = season_run.check_standings(conn, api, config, season)
        for item in checks:
            status = "PASS" if item.passed else ("FAIL" if item.acceptance else "WARN")
            typer.echo(f"{item.season}  {status}  {item.name:<26} {item.detail}")
        failed = [item for item in checks if item.acceptance and not item.passed]
        typer.echo(f"acceptance: {len(failed)} of {sum(item.acceptance for item in checks)} checks failed")
        if failed or not checks:
            raise typer.Exit(1)
        return
    day = _day(date)
    with closing(_migrated_db(config)) as conn:
        for season_id in season or [season_run.season_of(conn, day)]:
            typer.echo(season_run.standings_text(conn, config, season_id, day))


def _day(text: str | None) -> str:
    """A YYYY-MM-DD option, today (UTC) if not given."""
    if text is None:
        return datetime.now(timezone.utc).date().isoformat()
    try:
        return date_type.fromisoformat(text).isoformat()
    except ValueError as error:
        raise typer.BadParameter(f"not a YYYY-MM-DD date: {text}", param_hint="--date") from error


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
