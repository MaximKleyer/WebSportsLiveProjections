"""`nhl daily --date YYYY-MM-DD` (Phase 8): pull the day's data, predict its games, flag bets, report.

1. Pull. The current season's schedule and results from the NHL API (as `nhl ingest`), then xG
   for finished games that lack it (as `nhl xg`), and each team's goalies from the page of the
   day's games (`goalie_rosters`). Starters: announcements from a CSV (sports.nhl.starters),
   since the NHL publishes none before puck drop. Lines: a CSV, and The Odds API's current odds
   when ODDS_API_KEY is set. Then the closing lines of games that have started are marked and
   bets on finished games settled (as `nhl settle`).
2. Predict every game of the date that has not started, as of the moment the pull finished:
   ratings from games on earlier dates, and whatever starters, goalie lists and lines are known
   by then. With no starter on record, the team's likeliest goalies are weighed by their
   chances. Each prediction is appended to `predictions`, with the market's main total and
   P(over) when a total is known.
3. Flag bets on those games against the lines known when they were predicted (as `nhl bets`).
4. Report: outputs/daily/YYYY-MM-DD.md (the games, the bets, the record so far and the season
   odds), with the predictions and the bets as CSV beside it.

A game that has started is never predicted: its actual starter may already be on record, and
using it would be the backtest's leak.
"""

import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.betting import lines as market_lines
from core.betting import markets, odds_api
from core.betting.odds import american_odds, no_vig_probabilities
from core.config import Config, model_version, pins_code
from core.data import db
from core.data.snapshots import Snapshot
from core.data.store import GoalieRosterRow, upsert
from core.eval.backtest import GamePrediction
from core.game_model import derived
from pipelines import bets_run, season_run
from sports.nhl import ingest as nhl_ingest
from sports.nhl import starters as nhl_starters
from sports.nhl import xg as nhl_xg
from sports.nhl.adapter import NhlAdapter
from sports.nhl.xg import season_label

_INSERT_PREDICTION = """
INSERT INTO predictions (game_id, model_version, created_ts, as_of, home_xg, away_xg, p_home_win, p_home_pl,
                         p_over, total_line, dist_blob)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""
_DAY_GAMES_SQL = """
SELECT g.game_id, g.season, g.game_type, g.start_ts, g.home_id, g.away_id, h.abbrev AS home, a.abbrev AS away,
       v.eastern_utc_offset_min AS eastern_offset
FROM games g JOIN teams h ON h.team_id = g.home_id JOIN teams a ON a.team_id = g.away_id
LEFT JOIN game_venues v ON v.game_id = g.game_id
WHERE g.date = ? ORDER BY g.start_ts, g.game_id
"""
# Finished games of seasons that have an earlier one to train xG on, still without xG.
_MISSING_XG_SQL = """
SELECT count(*) FROM games g JOIN team_game_stats t ON t.game_id = g.game_id
WHERE g.home_score IS NOT NULL AND t.xg_5v5 IS NULL AND g.season > (SELECT min(season) FROM games)
"""


@dataclass(frozen=True)
class Pulled:
    """What the run fetched and brought up to date before predicting."""

    season: int | None  # the season ingested; None offline
    new_results: int  # games that gained a result
    xg_rescored: bool
    rosters: int  # teams whose goalies were listed
    starters: int  # announcements imported
    quotes: int  # market quotes stored
    odds: str  # what happened with live odds
    closing_marked: int
    settled: int


@dataclass(frozen=True)
class DailyGame:
    game_id: int
    season: int
    start_ts: str
    eastern_offset: int | None  # minutes from UTC, at the game's time
    home: str
    away: str
    prediction: GamePrediction | None  # None if the game had started
    pred_id: int | None
    p_home_pl: float | None  # home giving the configured puck line (betting.puck_line)
    total_line: float | None
    p_over: float | None
    market_home: float | None  # no-vig P(home wins), the mean over the books quoting both sides
    books: int


@dataclass(frozen=True)
class DailyRun:
    day: str
    now: str  # when the run predicted: every prediction's as_of and created_ts
    model_version: str
    puck_line: float  # the handicap behind DailyGame.p_home_pl
    total_lines: tuple[float, ...]  # totals every game is priced at (daily.total_lines), besides the market's
    pulled: Pulled
    games: list[DailyGame]
    flags: bets_run.FlagRun
    ledger: bets_run.Ledger
    season: season_run.SeasonRun | None
    goalie_names: dict[int, str] = field(default_factory=dict)


def next_game_day(conn: sqlite3.Connection, now: str) -> str:
    """The date of the next game to start: the default day to run for."""
    row = conn.execute("SELECT date FROM games WHERE start_ts > ? ORDER BY start_ts LIMIT 1", (now,)).fetchone()
    if row is None:
        raise ValueError(f"no game starts after {now}; run `nhl ingest` for the new season's schedule")
    return row[0]


def run(
    conn: sqlite3.Connection,
    config: Config,
    day: str,
    *,
    clock: Callable[[], str] = db.now_ts,
    api: nhl_ingest.NhlApi | None = None,
    odds_events: Sequence[dict[str, Any]] | None = None,
    odds_note: str = "none fetched",
    starters_csv: Path | None = None,
    lines_csv: Path | None = None,
    season_odds: bool = True,
) -> DailyRun:
    """The whole day's run. `api` None is offline: the database as it is, plus the CSVs.

    `clock` tells the time. The predictions are made as of its reading once the pull is over, and
    after the last goalie list fetched, so that they see it.
    """
    version = model_version(config)
    pulled, fetched, names = _pull(conn, config, day, clock, api, odds_events, odds_note, starters_csv, lines_csv)
    now = clock() if fetched is None else max(clock(), db.format_ts(db.parse_ts(fetched) + timedelta(seconds=1)))
    adapter = NhlAdapter(conn, config)
    games = _predict(conn, config, adapter, day, now, version)
    flags = bets_run.flag(conn, config, [g.game_id for g in games if g.pred_id is not None], version)
    predicted = [g for g in games if g.prediction is not None]
    simulation = None
    if season_odds and predicted:
        simulation = season_run.run(conn, config, day, season=predicted[0].season, adapter=adapter)
    return DailyRun(day, now, version, config["betting.puck_line"], tuple(config["daily.total_lines"]), pulled, games,
                    flags, bets_run.ledger(conn), simulation, names)


def _pull(
    conn: sqlite3.Connection,
    config: Config,
    day: str,
    clock: Callable[[], str],
    api: nhl_ingest.NhlApi | None,
    odds_events: Sequence[dict[str, Any]] | None,
    odds_note: str,
    starters_csv: Path | None,
    lines_csv: Path | None,
) -> tuple[Pulled, str | None, dict[int, str]]:
    """Bring the database up to date. Returns what was pulled, when the last goalie list was
    fetched (None if none was), and the goalies' names for the report."""
    results_before = conn.execute("SELECT count(*) FROM games WHERE home_score IS NOT NULL").fetchone()[0]
    season = None
    if api is not None:
        season = max(api.seasons())
        nhl_ingest.ingest_season(conn, api, season, game_types=config["ingest.game_types"], settled=False,
                                 workers=config["ingest.workers"], progress_every=config["ingest.progress_every"])
    new_results = conn.execute("SELECT count(*) FROM games WHERE home_score IS NOT NULL").fetchone()[0] - results_before
    rescore = conn.execute(_MISSING_XG_SQL).fetchone()[0] > 0
    if rescore:
        nhl_xg.run(conn, nhl_xg.XgSpec.from_config(config), model_version=model_version(config),
                   n_bins=config["xg.calibration_bins"])
    rosters, fetched, names = _goalie_lists(conn, api, day, clock) if api is not None else ({}, None, {})
    now = clock()
    with db.transaction(conn):
        starters = nhl_starters.store(conn, nhl_starters.read_csv(starters_csv)) if starters_csv else 0
        quotes = market_lines.read_csv(lines_csv) if lines_csv else []
        if odds_events:
            fetched = odds_api.market_lines(conn, odds_events, config["odds_api.match_window_minutes"])
            quotes += fetched.lines
            odds_note += f"; {len(fetched.unmatched)} events matched no game" if fetched.unmatched else ""
        market_lines.store(conn, quotes)
        closing = market_lines.mark_closing(conn, now)
        settled = bets_run.settle(conn, config)
    pulled = Pulled(season, new_results, rescore, len(rosters), starters, len(quotes), odds_note, closing, settled)
    return pulled, fetched, names


def _goalie_lists(
    conn: sqlite3.Connection, api: nhl_ingest.NhlApi, day: str, clock: Callable[[], str]
) -> tuple[dict[int, list[int]], str | None, dict[int, str]]:
    """Each team's goalies from the page of every game of the day not yet started, stored as known
    when fetched. Returns them, the time of the last fetch, and the goalies' names."""
    rosters: dict[int, list[int]] = {}
    names: dict[int, str] = {}
    fetched = None
    games = conn.execute("SELECT game_id FROM games WHERE date = ? AND start_ts > ? ORDER BY start_ts", (day, clock()))
    for (game_id,) in games.fetchall():
        landing = api.landing(game_id)
        fetched = clock()
        listed = nhl_ingest.parse_goalie_roster(landing)
        with db.transaction(conn):
            upsert(conn, [GoalieRosterRow(team, goalie, fetched) for team, goalies in listed.items() for goalie in goalies])
        rosters |= listed
        names |= nhl_ingest.parse_goalie_names(landing)
    return rosters, fetched, names


def _predict(
    conn: sqlite3.Connection, config: Config, adapter: NhlAdapter, day: str, now: str, version: str
) -> list[DailyGame]:
    """Predict the day's games that have not started, as of `now`, and append them to `predictions`."""
    as_of = db.parse_ts(now)
    handicap = config["betting.puck_line"]
    vig_removal = config["betting.vig_removal"]
    games = []
    with db.transaction(conn):
        for row in conn.execute(_DAY_GAMES_SQL, (day,)).fetchall():
            if row["start_ts"] <= now:
                games.append(DailyGame(row["game_id"], row["season"], row["start_ts"], row["eastern_offset"],
                                       row["home"], row["away"], None, None, None, None, None, None, 0))
                continue
            prediction = GamePrediction(row["game_id"], row["season"], as_of,
                                        adapter.build_features(row["game_id"], as_of),
                                        adapter.score_distribution(row["game_id"], as_of))
            quotes = market_lines.known_quotes(conn, Snapshot(now, day), row["game_id"])
            total = market_lines.main_total(quotes, vig_removal)
            p_over = None if total is None else derived.market_outcome(prediction.dist, markets.TOTAL, "over", total).win
            p_home_pl = derived.p_home_puck_line(prediction.dist, handicap)
            pred_id = conn.execute(_INSERT_PREDICTION, (
                row["game_id"], version, now, now, prediction.features["lambda_home"],
                prediction.features["lambda_away"], derived.p_home_win(prediction.dist), p_home_pl, p_over, total,
                prediction.dist.to_bytes(),
            )).lastrowid
            market_home, books = _market_home(quotes, vig_removal)
            games.append(DailyGame(row["game_id"], row["season"], row["start_ts"], row["eastern_offset"], row["home"],
                                   row["away"], prediction, pred_id, p_home_pl, total, p_over, market_home, books))
    return games


def _market_home(quotes: Sequence[market_lines.MarketLine], vig_removal: str) -> tuple[float | None, int]:
    """The moneyline's no-vig P(home wins), averaged over the books that quote both sides."""
    home = [no_vig_probabilities(pair.prices, vig_removal)[0]
            for pair in market_lines.pairs(quotes) if pair.first.market == markets.MONEYLINE]
    return (float(np.mean(home)) if home else None), len(home)


# --- Outputs ------------------------------------------------------------------------------------


def write(result: DailyRun, outputs: Path) -> list[Path]:
    """The report and the two tables, in outputs/daily/. Returns their paths."""
    folder = outputs / "daily"
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f"{result.day}.md", folder / f"{result.day}_predictions.csv", folder / f"{result.day}_bets.csv"]
    paths[0].write_text(report_markdown(result), encoding="utf-8")
    predictions_table(result).to_csv(paths[1], index=False)
    bets_table(result).to_csv(paths[2], index=False)
    return paths


def predictions_table(result: DailyRun) -> pd.DataFrame:
    rows = []
    for game in result.games:
        row = {"game_id": game.game_id, "start_ts": game.start_ts, "away": game.away, "home": game.home,
               "pred_id": game.pred_id}
        if game.prediction is not None:
            features, projected = game.prediction.features, project(game, result)
            row |= {
                "away_starter": _starters_text(features["away_starter_odds"], features["away_starter_source"], {}),
                "home_starter": _starters_text(features["home_starter_odds"], features["home_starter_source"], {}),
                "away_goals": projected.away_goals, "home_goals": projected.home_goals,
                "p_away_win": 1 - projected.p_home, "p_home_win": projected.p_home,
                f"p_away_minus_{result.puck_line:g}": projected.away_minus, f"p_home_minus_{result.puck_line:g}": game.p_home_pl,
                "expected_total": projected.total,
                **{f"p_over_{line:g}": chance for line, chance in projected.overs},
                "market_total_line": game.total_line, "p_over_market_line": game.p_over,
                "market_p_home_win": game.market_home, "books": game.books,
                "lambda_away": features["lambda_away"], "lambda_home": features["lambda_home"],
            }
        else:
            row["skipped"] = "started before the run"
        rows.append(row)
    return pd.DataFrame(rows)


def bets_table(result: DailyRun) -> pd.DataFrame:
    matchups = {game.game_id: f"{game.away} @ {game.home}" for game in result.games}
    return pd.DataFrame([{
        "game_id": bet.game_id, "game": matchups.get(bet.game_id), "pred_id": bet.pred_id,
        "market": bet.candidate.quote.market, "side": bet.candidate.quote.side, "line": bet.candidate.quote.line,
        "price": bet.candidate.quote.price_american, "book": bet.candidate.quote.book,
        "model_probability": bet.candidate.model_probability, "market_probability": bet.candidate.market_probability,
        "edge": bet.candidate.edge, "stake": bet.stake,
    } for bet in result.flags.flagged], columns=["game_id", "game", "pred_id", "market", "side", "line", "price", "book",
                                                  "model_probability", "market_probability", "edge", "stake"])


def report_markdown(result: DailyRun) -> str:
    pulled = result.pulled
    predicted = [g for g in result.games if g.prediction is not None]
    started = len(result.games) - len(predicted)
    lines = [
        f"# NHL daily: {result.day}",
        "",
        f"model_version `{result.model_version}`; predictions made {result.now}, each from what was known then."
        + ("" if pins_code(result.model_version) else " The code had uncommitted changes, so this version does not pin"
           " it: run from a clean commit for predictions and bets to keep."),
        f"{len(result.games)} games on the date: {len(predicted)} predicted"
        + (f", {started} not (they had started)." if started else "."),
        "",
        "Pulled: " + ("offline, the database as it was" if pulled.season is None else
                      f"the {season_label(pulled.season)} schedule and results from the NHL")
        + f"; {pulled.new_results} games gained a result" + ("; xG brought up to date" if pulled.xg_rescored else "")
        + f". Starters: {pulled.starters} announcements imported. Lines: {pulled.quotes} quotes stored"
        + f" (live odds: {pulled.odds}). {pulled.closing_marked} closing quotes marked, {pulled.settled} bets settled.",
    ]
    lines += ["", "## Games", ""]
    if predicted:
        header, rows = projection_rows(result)
        lines += ["| " + " | ".join(header) + " |", "|" + "|".join("---" if i < 2 else "---:" for i in range(len(header))) + "|"]
        lines += ["| " + " | ".join(row) + " |" for row in rows]
        lines += ["", PROJECTION_NOTE, "", "Goalies (away / home):", ""]
        lines += [f"- {game.away} @ {game.home}: {_goalies(game, result.goalie_names)}" for game in predicted]
    else:
        lines.append("No game left to predict on this date.")
    lines += ["", "## Bets", ""]
    if result.flags.flagged:
        lines += ["| Game | Bet | Price | Book | Model | Market | Edge | Stake |", "|---|---|---:|---|---:|---:|---:|---:|"]
        for row in bets_table(result).itertuples(index=False):
            line = "" if pd.isna(row.line) else f" {row.line:+g}" if row.market == markets.PUCK_LINE else f" {row.line:g}"
            lines.append(f"| {row.game} | {row.market} {row.side}{line} | {row.price:+d} | {row.book}"
                         f" | {row.model_probability:.1%} | {row.market_probability:.1%} | {row.edge:+.1%}"
                         f" | {row.stake:.4g} |")
    else:
        lines.append("None flagged.")
    skipped = {reason for reason in result.flags.skipped.values()}
    if skipped:
        lines.append("Games without bets: " + "; ".join(sorted(skipped)) + ".")
    ledger = result.ledger
    lines += ["", "## Record", ""]
    if ledger.bets:
        clv_text = "no closing lines yet" if ledger.mean_clv is None else f"{ledger.mean_clv:+.2%} over {ledger.with_clv}"
        lines.append(f"{ledger.bets} bets settled, staked {ledger.staked:.4g}, profit {ledger.profit:+.4g}"
                     f" (ROI {ledger.profit / ledger.staked:+.2%}); mean CLV {clv_text}.")
    else:
        lines.append("No bet settled yet.")
    if result.season is not None:
        lines += ["", "## Season odds", "", season_odds_markdown(result.season)]
    return "\n".join(lines) + "\n"


PROJECTION_NOTE = (
    "Score is the expected final score (away-home), overtime and shootout winners counting one more goal. Fair odds"
    " are the model's win probabilities as American odds, without a margin. Fav is the favourite covering the puck"
    " line; Over is the chance the total goes over the line. Market is the no-vig moneyline for the home team and the"
    " books' main total, with the model's chance of the over, when lines are known."
)


@dataclass(frozen=True)
class Projection:
    away_goals: float
    home_goals: float
    p_home: float  # moneyline, calibrated
    favourite: str
    favourite_minus: float  # P(the favourite covers minus the puck line)
    away_minus: float  # P(away covers minus the puck line)
    total: float  # expected goals in the final score
    overs: tuple[tuple[float, float], ...]  # (line, P(over)) for the run's total lines


def project(game: DailyGame, result: DailyRun) -> Projection:
    """What a predicted game looks like in numbers: its expected score, moneyline, puck line and totals."""
    dist = game.prediction.dist
    home_goals, away_goals = derived.expected_score(dist)
    p_home = derived.p_home_win(dist)
    away_minus = derived.market_outcome(dist, markets.PUCK_LINE, "away", -result.puck_line).win
    home_favoured = p_home >= 0.5
    return Projection(
        away_goals=away_goals,
        home_goals=home_goals,
        p_home=p_home,
        favourite=game.home if home_favoured else game.away,
        favourite_minus=game.p_home_pl if home_favoured else away_minus,
        away_minus=away_minus,
        total=derived.expected_total(dist),
        overs=tuple((line, derived.market_outcome(dist, markets.TOTAL, "over", line).win) for line in result.total_lines),
    )


def projection_rows(result: DailyRun) -> tuple[list[str], list[list[str]]]:
    """The predicted games as table cells, market columns only when some game has lines."""
    predicted = [game for game in result.games if game.prediction is not None]
    with_market = any(game.market_home is not None or game.total_line is not None for game in predicted)
    header = ["Time (ET)", "Game", "Score (away-home)", "Win % (away-home)", "Fair odds", f"Fav -{result.puck_line:g}",
              "Total",
              *(f"Over {line:g}" for line in result.total_lines), *(["Market", "Market total"] if with_market else [])]
    rows = []
    for game in predicted:
        projected = project(game, result)
        row = [
            _eastern(game),
            f"{game.away} @ {game.home}",
            f"{projected.away_goals:.1f}-{projected.home_goals:.1f}",
            f"{1 - projected.p_home:.1%} - {projected.p_home:.1%}",
            f"{_fair(1 - projected.p_home)} / {_fair(projected.p_home)}",
            f"{projected.favourite} {projected.favourite_minus:.0%}",
            f"{projected.total:.2f}",
            *(f"{chance:.0%}" for _, chance in projected.overs),
        ]
        if with_market:
            row += ["-" if game.market_home is None else f"{game.home} {game.market_home:.1%}",
                    "-" if game.total_line is None else f"{game.total_line:.1f}: over {game.p_over:.0%}"]
        rows.append(row)
    return header, rows


def summary_text(result: DailyRun) -> str:
    """The run for a terminal: every predicted game's numbers, goalies and bets."""
    predicted = [game for game in result.games if game.prediction is not None]
    started = len(result.games) - len(predicted)
    lines = [f"{result.day}: {len(predicted)} of {len(result.games)} games predicted as of {result.now}"
             f" (model_version {result.model_version})" + (f"; {started} had started" if started else "")]
    if not predicted:
        return "\n".join(lines)
    header, rows = projection_rows(result)
    widths = [max(len(cell) for cell in column) for column in zip(header, *rows)]
    for cells in (header, *rows):
        lines.append("  ".join(cell.ljust(width) if i < 2 else cell.rjust(width)
                               for i, (cell, width) in enumerate(zip(cells, widths))).rstrip())
    lines += ["", "Goalies (away / home):"]
    lines += [f"  {game.away} @ {game.home}: {_goalies(game, result.goalie_names)}" for game in predicted]
    if result.flags.flagged:
        lines += ["", "Bets:"]
        for row in bets_table(result).itertuples(index=False):
            line = "" if pd.isna(row.line) else f" {row.line:+g}" if row.market == markets.PUCK_LINE else f" {row.line:g}"
            lines.append(f"  {row.game}: {row.market} {row.side}{line} {row.price:+d} at {row.book}, model"
                         f" {row.model_probability:.1%} vs market {row.market_probability:.1%}, edge {row.edge:+.1%},"
                         f" stake {row.stake:.4g}")
    else:
        lines += ["", "No bets flagged" + ("" if not result.flags.skipped else
                                           ": " + "; ".join(sorted(set(result.flags.skipped.values()))))]
    return "\n".join(lines)


def _fair(probability: float) -> str:
    """A probability as American odds without a margin."""
    if not 0 < probability < 1:
        return "-"
    return f"{american_odds(1 / probability):+d}"


def _goalies(game: DailyGame, names: dict[int, str]) -> str:
    features = game.prediction.features
    return " / ".join(_starters_text(features[f"{side}_starter_odds"], features[f"{side}_starter_source"], names)
                      for side in ("away", "home"))


def season_odds_markdown(season: season_run.SeasonRun) -> str:
    table = season.table.sort_values(["conference", "points_mean"], ascending=[True, False])
    lines = [
        f"{season.n_sims:,} simulated seasons of {season_label(season.season)} from {season.day}"
        f" (rating spread x{season.scale.value:.2f}).",
        "",
        "| Team | Conference | Pts | Projected | Playoffs | Division | Cup |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in table.itertuples(index=False):
        lines.append(f"| {row.abbrev} | {row.conference} | {row.points} | {row.points_mean:.1f}"
                     f" | {row.playoffs:.1%} | {row.division_title:.1%} | {row.series_4:.1%} |")
    return "\n".join(lines)


def _starters_text(odds: Sequence[tuple[int, float]], source: str | None, names: dict[int, str]) -> str:
    if not odds:
        return "team mix"
    if len(odds) == 1 and source != "likely":
        return f"{names.get(odds[0][0], odds[0][0])} ({source})"
    return ", ".join(f"{names.get(goalie, goalie)} {chance:.0%}" for goalie, chance in odds)


def _eastern(game: DailyGame) -> str:
    if game.eastern_offset is None:
        return game.start_ts[11:16] + " UTC"
    moment = db.parse_ts(game.start_ts) + timedelta(minutes=game.eastern_offset)
    return moment.strftime("%I:%M %p").lstrip("0")
