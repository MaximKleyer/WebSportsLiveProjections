"""The `nhl` command-line interface. What it prints is laid out in pipelines.display.

Each command imports what it needs when it runs: loading every pipeline, with pandas, scipy,
statsmodels and scikit-learn behind them, took nearly three seconds before any command
(`--help` included) could start.

numpy's linear algebra runs on one thread unless the environment says otherwise: its matrices
here are small (a ratings fit is 66 by 66) and starting threads cost more than they gave, the
more so with other programs busy. On the first PC, with 12 threads available, a full replay of
the earlier seasons took 217 s with numpy's default threads and 133 s with one; the xG fit, the
largest matrices, 176 s and 162 s.
"""

from __future__ import annotations

import os

for _threads in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):  # before numpy loads
    os.environ.setdefault(_threads, "1")

import logging
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import date as date_type
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from core.config import PROJECT_ROOT, Config, load_config, model_version

if TYPE_CHECKING:
    from core.betting import odds_api
    from core.data.http import CachedJsonClient
    from sports.nhl import ingest as nhl_ingest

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
    from core.data import db
    from pipelines import display

    config: Config = ctx.obj
    path = config.path("paths.db")
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(db.connect(path)) as conn:
        applied = db.migrate(conn)
    display.console().print(display.migrate_view([migration.filename for migration in applied], path))


@app.command("model-version")
def show_model_version(ctx: typer.Context) -> None:
    """Print the model_version stamped on predictions: git short hash + config digest."""
    typer.echo(model_version(ctx.obj))


@app.command()
def ingest(ctx: typer.Context, season: Seasons = None) -> None:
    """Load schedules, results, boxscores, play-by-play and goalies; raw JSON is cached."""
    from rich.text import Text

    from pipelines import display
    from sports.nhl import ingest as nhl_ingest

    config: Config = ctx.obj
    _log_progress()
    out = display.console()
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
            out.print(display.ingest_line(result))
            if result.kept_unscheduled:
                out.print(Text(f"  no longer scheduled but referenced, kept: {result.kept_unscheduled}", style=display.WARN))
            for game_id, error in sorted(result.failed.items()):
                _error(f"  failed {game_id}: {error}")
            failures += len(result.failed)
    if failures:
        raise typer.Exit(1)


@app.command()
def verify(ctx: typer.Context, season: Seasons = None) -> None:
    """Check ingested games against the official schedule and the boxscores (Phase 1 acceptance)."""
    from pipelines import display
    from sports.nhl import verify as nhl_verify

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
    display.console().print(display.checks_view(checks))
    if any(check.acceptance and not check.passed for check in checks):
        raise typer.Exit(1)


@app.command()
def xg(ctx: typer.Context) -> None:
    """Fit walk-forward xG models, score every shot, and report held-out log loss vs a distance-only baseline."""
    from pipelines import display
    from sports.nhl import xg as nhl_xg

    config: Config = ctx.obj
    version = model_version(config)
    spec = nhl_xg.XgSpec.from_config(config)
    with closing(_migrated_db(config)) as conn:
        result = nhl_xg.run(conn, spec, model_version=version, n_bins=config["xg.calibration_bins"])
    if not result.evaluations:
        _error("no season has an earlier season to train on; ingest at least two seasons")
        raise typer.Exit(1)
    outputs = config.path("paths.outputs")
    outputs.mkdir(parents=True, exist_ok=True)
    (outputs / "xg_report.md").write_text(nhl_xg.report_markdown(result, version), encoding="utf-8")
    (outputs / "xg_calibration.svg").write_text(nhl_xg.calibration_svg(result), encoding="utf-8")
    display.console().print(display.xg_view(result, outputs))
    if not nhl_xg.passed(result):
        raise typer.Exit(1)


@app.command()
def backtest(ctx: typer.Context, season: Seasons = None) -> None:
    """Walk-forward predictions for every finished game; stored when the model version is a clean commit."""
    from pipelines import backtest_run, display

    config: Config = ctx.obj
    version = model_version(config)
    with closing(_migrated_db(config)) as conn:
        finished = [row[0] for row in conn.execute(
            "SELECT DISTINCT season FROM games WHERE home_score IS NOT NULL ORDER BY season")]
        unknown = sorted(set(season or []) - set(finished))
        if unknown:
            raise typer.BadParameter(f"no finished games in seasons {unknown}", param_hint="--season")
        result = backtest_run.run(conn, config, sorted(season or finished), version)
    display.console().print(display.backtest_view(version, result))


@app.command()
def report(
    ctx: typer.Context,
    rerun: Annotated[bool, typer.Option("--rerun", help="Backtest again even if this model_version is stored.")] = False,
) -> None:
    """Score the backtest against its baselines: no starters, ratings only, goals only, always home."""
    from pipelines import backtest_report, display

    config: Config = ctx.obj
    with closing(_migrated_db(config)) as conn:
        try:
            result = backtest_report.run(conn, config, rerun=rerun)
        except backtest_report.NothingToScore as error:
            _error(f"{error}; run `nhl ingest` and `nhl xg` first")
            raise typer.Exit(1) from error
    outputs = config.path("paths.outputs")
    outputs.mkdir(parents=True, exist_ok=True)
    (outputs / "backtest_report.md").write_text(backtest_report.report_markdown(result), encoding="utf-8")
    (outputs / "backtest_calibration.svg").write_text(backtest_report.calibration_svg(result), encoding="utf-8")
    display.console().print(display.report_view(result, outputs))


@lines_app.command("import")
def import_lines(
    ctx: typer.Context,
    path: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="CSV with the market_lines columns.")],
) -> None:
    """Import market lines from a CSV, then mark the closing lines of games that have started."""
    from core.betting import lines as market_lines
    from core.data import db
    from pipelines import display

    config: Config = ctx.obj
    try:
        quotes = market_lines.read_csv(path)
    except market_lines.LinesError as error:
        _error(f"{path.name}: {error}")
        raise typer.Exit(1) from error
    with closing(_migrated_db(config)) as conn, db.transaction(conn):
        unknown = sorted({q.game_id for q in quotes} - {row[0] for row in conn.execute("SELECT game_id FROM games")})
        if unknown:
            _error(f"{path.name}: unknown games {unknown[:10]}{' ...' if len(unknown) > 10 else ''}")
            raise typer.Exit(1)
        market_lines.store(conn, quotes)
        closed = market_lines.mark_closing(conn, db.now_ts())
    display.console().print(display.lines_imported(len(quotes), closed))


@lines_app.command("fetch")
def fetch_lines(ctx: typer.Context) -> None:
    """Fetch current odds from the `odds_source` (ESPN, free: the next game day's games; or The Odds
    API, with ODDS_API_KEY), then mark closing lines."""
    from rich.text import Text

    from core.betting import espn_odds, odds_api
    from core.betting import lines as market_lines
    from core.data import db
    from pipelines import daily_run, display

    config: Config = ctx.obj
    settings = _odds_settings(config)
    usage = None
    with closing(_migrated_db(config)) as conn:
        try:
            if _odds_source(config) == "espn":
                events = _espn_events(config, daily_run.next_game_day(conn, db.now_ts()))
            else:
                key = odds_api.api_key()
                with _odds_client(config) as client:
                    odds = odds_api.fetch(client, settings, key)
                events, usage = odds.events, odds.usage
        except (odds_api.OddsApiError, espn_odds.EspnOddsError) as error:
            _error(str(error))
            raise typer.Exit(1) from error
        with db.transaction(conn):
            fetched = odds_api.market_lines(conn, events, settings.match_window_minutes)
            market_lines.store(conn, fetched.lines)
            closed = market_lines.mark_closing(conn, db.now_ts())
    out = display.console()
    out.print(display.lines_fetched(len(events), len(fetched.lines), closed))
    if usage is not None:
        out.print(display.odds_usage(_quota(config, settings, usage, calls=1)))
    for event in fetched.unmatched:
        display.console(stderr=True).print(Text(f"  no game for {event}", style=display.WARN))


@lines_app.command("usage")
def lines_usage(ctx: typer.Context) -> None:
    """Show The Odds API credits used and left this quota month; the check costs none."""
    from core.betting import odds_api
    from pipelines import display

    config: Config = ctx.obj
    settings = _odds_settings(config)
    try:
        key = odds_api.api_key()
        with _odds_client(config) as client:
            usage = odds_api.check_usage(client, settings, key)
    except odds_api.OddsApiError as error:
        _error(str(error))
        raise typer.Exit(1) from error
    display.console().print(display.odds_usage(_quota(config, settings, usage, calls=0)))


ODDS_SOURCES = ("espn", "the_odds_api")


def _odds_source(config: Config) -> str:
    """Where live odds come from (`odds_source`): ESPN's public scoreboard or The Odds API."""
    source = config["odds_source"]
    if source not in ODDS_SOURCES:
        _error(f"odds_source must be one of {', '.join(ODDS_SOURCES)}, not {source!r}")
        raise typer.Exit(1)
    return source


def _espn_events(config: Config, day: str) -> list[dict]:
    """The day's games (YYYY-MM-DD) with odds on ESPN's scoreboard, as The Odds API's v4 events."""
    from core.betting import espn_odds
    from core.data import db

    settings = espn_odds.EspnSettings(base_url=config["espn_odds.base_url"])
    with _odds_client(config) as client:
        return espn_odds.fetch(client, settings, [date_type.fromisoformat(day)], db.now_ts())


def _odds_settings(config: Config) -> odds_api.OddsApiSettings:
    from core.betting import odds_api

    return odds_api.OddsApiSettings(
        base_url=config["odds_api.base_url"],
        sport=config["odds_api.sport"],
        regions=config["odds_api.regions"],
        markets=tuple(config["odds_api.markets"]),
        match_window_minutes=config["odds_api.match_window_minutes"],
    )


def _odds_client(config: Config) -> CachedJsonClient:
    from core.data.http import CachedJsonClient, HttpSettings, RawCache

    return CachedJsonClient(RawCache(config.path("paths.raw_cache")), HttpSettings(**config["ingest.http"]))


def _quota(config: Config, settings: odds_api.OddsApiSettings, usage: odds_api.Usage, *, calls: int) -> odds_api.QuotaStatus:
    from core.betting import odds_api

    today = datetime.now(timezone.utc).date()
    return odds_api.quota_status(usage, settings, config["odds_api.quota_reset_day"], today, calls)


@starters_app.command("import")
def import_starters(
    ctx: typer.Context,
    path: Annotated[Path, typer.Argument(
        exists=True, dir_okay=False, help="CSV: game_id,side,goalie_id,status,snapshot_ts.")],
) -> None:
    """Import projected and confirmed starters (the NHL publishes none before puck drop)."""
    from core.data import db
    from pipelines import display
    from sports.nhl import starters as nhl_starters

    config: Config = ctx.obj
    with closing(_migrated_db(config)) as conn:
        try:
            announcements = nhl_starters.read_csv(path)
            with db.transaction(conn):
                stored = nhl_starters.store(conn, announcements)
        except nhl_starters.StartersError as error:
            _error(f"{path.name}: {error}")
            raise typer.Exit(1) from error
    display.console().print(display.starters_imported(stored))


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
        "--offline", help="Skip the NHL API and live odds: use the database as it is.")] = False,
) -> None:
    """The day's pipeline: pull games, starters and lines; predict; flag bets; write a report."""
    from core.betting import lines as market_lines
    from core.data import db
    from pipelines import daily_run, display
    from sports.nhl import starters as nhl_starters

    config: Config = ctx.obj
    _log_progress()
    with closing(_migrated_db(config)) as conn:
        day = _day(date) if date else daily_run.next_game_day(conn, db.now_ts())
        try:
            events, note, quota = ([], "offline", None) if offline else _live_odds(config, day)
            if offline:
                result = daily_run.run(conn, config, day, clock=db.now_ts, odds_note=note, starters_csv=starters,
                                       lines_csv=lines)
            else:
                with _nhl_api(config) as api:
                    result = daily_run.run(conn, config, day, clock=db.now_ts, api=api, odds_events=events,
                                           odds_note=note, odds_quota=quota, starters_csv=starters, lines_csv=lines)
        except (market_lines.LinesError, nhl_starters.StartersError) as error:
            _error(str(error))
            raise typer.Exit(1) from error
    paths = daily_run.write(result, config.path("paths.outputs"))
    display.console().print(display.daily_view(result, paths))


def _live_odds(config: Config, day: str) -> tuple[list[dict], str, odds_api.QuotaStatus | None]:
    """Current odds from the `odds_source`, or no odds and why (the day's run goes on without them):
    ESPN's for the day's games, or The Odds API's with the account's standing after the request."""
    from core.betting import espn_odds, odds_api

    if _odds_source(config) == "espn":
        try:
            events = _espn_events(config, day)
        except espn_odds.EspnOddsError as error:
            return [], f"ESPN failed: {error}", None
        books = sorted({book["title"] for event in events for book in event["bookmakers"]})
        return events, f"ESPN ({', '.join(books) or 'no lines yet'}), {len(events)} games", None
    try:
        key = odds_api.api_key()
    except odds_api.OddsApiError:
        return [], f"{odds_api.API_KEY_VARIABLE} not set", None
    settings = _odds_settings(config)
    try:
        with _odds_client(config) as client:
            odds = odds_api.fetch(client, settings, key)
    except odds_api.OddsApiError as error:
        return [], f"The Odds API failed: {error}", None
    quota = None if odds.usage is None else _quota(config, settings, odds.usage, calls=1)
    return odds.events, f"The Odds API, {len(odds.events)} events", quota


@app.command()
def bets(
    ctx: typer.Context,
    date: Annotated[list[str], typer.Option("--date", "-d", help="Game date YYYY-MM-DD; repeatable.")],
) -> None:
    """Flag bets on a date's games: their stored predictions against the lines known when they were made."""
    from pipelines import bets_run, display

    config: Config = ctx.obj
    version = model_version(config)
    with closing(_migrated_db(config)) as conn:
        marks = ", ".join("?" * len(date))
        games = {row[0]: f"{row[1]} @ {row[2]}" for row in conn.execute(
            "SELECT g.game_id, a.abbrev, h.abbrev FROM games g JOIN teams a ON a.team_id = g.away_id"
            f" JOIN teams h ON h.team_id = g.home_id WHERE g.date IN ({marks}) ORDER BY g.start_ts, g.game_id", date)}
        result = bets_run.flag(conn, config, list(games), version)
    display.console().print(display.bets_view(version, result, games))


@app.command()
def settle(ctx: typer.Context) -> None:
    """Grade bets on finished games; record closing prices and CLV."""
    from core.betting import lines as market_lines
    from core.data import db
    from pipelines import bets_run, display

    config: Config = ctx.obj
    with closing(_migrated_db(config)) as conn:
        with db.transaction(conn):
            market_lines.mark_closing(conn, db.now_ts())
            changed = bets_run.settle(conn, config)
        totals = bets_run.ledger(conn)
    display.console().print(display.settle_view(changed, totals))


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
    from pipelines import display, season_run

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
    display.console().print(display.simulate_view(result, outputs))


def _simulate_backtest(config: Config, n_sims: int) -> None:
    from pipelines import display, season_run

    with closing(_migrated_db(config)) as conn:
        result = season_run.backtest(conn, config, n_sims)
    if not result.rows:
        _error("no complete season after the burn-in to check")
        raise typer.Exit(1)
    outputs = config.path("paths.outputs")
    outputs.mkdir(parents=True, exist_ok=True)
    path = outputs / "season_sim_backtest.md"
    path.write_text(season_run.backtest_markdown(result, model_version(config)), encoding="utf-8")
    display.console().print(display.simulate_backtest_view(result, path))


@app.command()
def power(
    ctx: typer.Context,
    date: Annotated[str | None, typer.Option(
        "--date", "-d", help="Rankings before this date's games (YYYY-MM-DD). Default: today.")] = None,
    season: Annotated[int | None, typer.Option(
        "--season", "-s", help="NHL season id such as 20262027. Default: that of the first game from --date on.")] = None,
) -> None:
    """Power rankings: overall, offense, defense and goalies as the model rates each team, with 5v5 play,
    special teams and discipline, each scored 0-100 against earlier seasons' teams."""
    from pipelines import display, power_run

    config: Config = ctx.obj
    day = _day(date)
    with closing(_migrated_db(config)) as conn:
        try:
            result = power_run.run(conn, config, day, season=season)
        except power_run.NoReference as error:
            _error(f"{error}; ingest an earlier season first")
            raise typer.Exit(1) from error
    paths = power_run.write(result, config.path("paths.outputs"))
    display.console().print(display.power_view(result, paths))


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
    from pipelines import display, season_run

    config: Config = ctx.obj
    out = display.console()
    if check:
        with _nhl_api(config) as api, closing(_migrated_db(config)) as conn:
            checks = season_run.check_standings(conn, api, config, season)
        out.print(display.checks_view(checks))
        if not checks or any(item.acceptance and not item.passed for item in checks):
            raise typer.Exit(1)
        return
    day = _day(date)
    with closing(_migrated_db(config)) as conn:
        for season_id in season or [season_run.season_of(conn, day)]:
            out.print(display.standings_view(season_run.standings_tables(conn, config, season_id, day)))


def _day(text: str | None) -> str:
    """A YYYY-MM-DD option, today (UTC) if not given."""
    if text is None:
        return datetime.now(timezone.utc).date().isoformat()
    try:
        return date_type.fromisoformat(text).isoformat()
    except ValueError as error:
        raise typer.BadParameter(f"not a YYYY-MM-DD date: {text}", param_hint="--date") from error


def _error(message: str) -> None:
    from rich.text import Text

    from pipelines import display

    display.console(stderr=True).print(Text(message, style=display.BAD))


def _log_progress() -> None:
    from rich.highlighter import NullHighlighter
    from rich.logging import RichHandler

    from pipelines import display

    handler = RichHandler(console=display.console(stderr=True), show_level=False, show_path=False, markup=False,
                          highlighter=NullHighlighter(), log_time_format="%H:%M:%S")
    logging.basicConfig(level=logging.INFO, format="%(message)s", handlers=[handler])
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one line per request is noise


@contextmanager
def _nhl_api(config: Config) -> Iterator[nhl_ingest.NhlApi]:
    from core.data.http import CachedJsonClient, HttpSettings, RawCache
    from sports.nhl import ingest as nhl_ingest

    cache = RawCache(config.path("paths.raw_cache"))
    with CachedJsonClient(cache, HttpSettings(**config["ingest.http"])) as client:
        today = datetime.now(timezone.utc).date()
        yield nhl_ingest.NhlApi(client, config["ingest.web_api"], config["ingest.stats_api"], today)


def _migrated_db(config: Config) -> sqlite3.Connection:
    from core.data import db

    path = config.path("paths.db")
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = db.connect(path)
    db.migrate(conn)
    return conn


def _seasons(api: nhl_ingest.NhlApi, config: Config, requested: list[int] | None) -> list[int]:
    from sports.nhl import ingest as nhl_ingest

    if not requested:
        return nhl_ingest.seasons_from(api, config["ingest.first_season"])
    unknown = sorted(set(requested) - set(api.seasons()))
    if unknown:
        raise typer.BadParameter(f"unknown NHL seasons: {unknown}", param_hint="--season")
    return sorted(requested)
