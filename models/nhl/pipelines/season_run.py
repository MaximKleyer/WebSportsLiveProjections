"""`nhl simulate` and `nhl standings`: season and playoff odds, and standings from results.

`simulate` plays out the rest of a season from a date, `season_sim.n_sims` times
(core.season.simulate), and writes the odds to outputs/season_sim.md and outputs/season_sim.csv.
Each simulated season draws every team's rating once from the ratings' posterior, with its
spread scaled by `season_sim.uncertainty_scale`. "fitted" fits that scale on the complete seasons
before the one simulated (after the burn-in), at `season_sim.scale_checkpoints` of each: how far
their teams' final points strayed from simulated means, against the spread the simulation gives
(`fit_uncertainty_scale`). Like everything else fitted, it sees only earlier seasons.

`simulate --backtest` checks the simulation walk-forward on the complete seasons (`backtest`).

`standings` prints standings from results (`standings_tables`). `standings --check` is the
Phase 7 acceptance check (sports.nhl.standings_check): each finished season's standings and
playoff bracket, rebuilt from its results, against NHL.com's.
"""

import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from core.config import Config, model_version
from core.data import db
from core.data.snapshots import Snapshot
from core.season.simulate import Simulation, SpreadCheck, fit_uncertainty_scale, simulate, simulate_points
from core.season.standings import Standings, rank
from sports.nhl import standings_check
from sports.nhl.adapter import PLAYOFFS, REGULAR_SEASON, NhlAdapter
from sports.nhl.ingest import NhlApi
from sports.nhl.tiebreakers import BEST_IN_CONFERENCE, DIVISION_TITLE, PRESIDENTS_TROPHY
from sports.nhl.verify import Check
from sports.nhl.xg import season_label

FITTED = "fitted"
ROUND_NAMES = ("2nd round", "Conf. final", "Final", "Cup")  # won at least 1, 2, 3, 4 series
TITLE_NAMES = {DIVISION_TITLE: "Division", BEST_IN_CONFERENCE: "Conference", PRESIDENTS_TROPHY: "Presidents'"}


@dataclass(frozen=True)
class Scale:
    """The factor on the posterior's spread, and what it was fit on (nothing if set in config)."""

    value: float
    checks: int
    seasons: tuple[int, ...]


@dataclass(frozen=True)
class SeasonRun:
    season: int
    day: str
    snapshot: Snapshot
    model_version: str
    n_sims: int
    seed: int
    scale: Scale
    played: int
    scheduled: int
    simulation: Simulation
    table: pd.DataFrame  # Simulation.summary() with team abbreviations and names


def season_of(conn: sqlite3.Connection, day: str) -> int:
    """The season of the first game on or after `day`, else the latest season."""
    row = conn.execute("SELECT season FROM games WHERE date >= ? ORDER BY start_ts LIMIT 1", (day,)).fetchone()
    season = row[0] if row is not None else conn.execute("SELECT max(season) FROM games").fetchone()[0]
    if season is None:
        raise ValueError("no games in the database; run `nhl ingest` first")
    return int(season)


def complete_seasons(conn: sqlite3.Connection) -> list[int]:
    """Seasons whose every regular-season game has a result."""
    rows = conn.execute(
        "SELECT season FROM games WHERE game_type = ? GROUP BY season HAVING count(*) = count(home_score)"
        " ORDER BY season", (REGULAR_SEASON,))
    return [row[0] for row in rows]


def after_regular_season(conn: sqlite3.Connection, config: Config, season: int) -> Snapshot:
    """What is known the day after the season's last regular-season game."""
    last = conn.execute(
        "SELECT max(date) FROM games WHERE season = ? AND game_type = ?", (season, REGULAR_SEASON)).fetchone()[0]
    day = (date.fromisoformat(last) + timedelta(days=1)).isoformat()
    return Snapshot.before_day(conn, day, config["backtest.as_of_lead_minutes"])


def run(
    conn: sqlite3.Connection,
    config: Config,
    day: str,
    *,
    season: int | None = None,
    n_sims: int | None = None,
    seed: int | None = None,
    adapter: NhlAdapter | None = None,
) -> SeasonRun:
    """Simulate `season` (by default the one `day` falls in) from the morning of `day`.

    `adapter` may be one already fit on this database (the daily run's), to reuse its fits.
    """
    adapter = adapter or NhlAdapter(conn, config)
    season = season or season_of(conn, day)
    snapshot = Snapshot.before_day(conn, day, config["backtest.as_of_lead_minutes"])
    n_sims = n_sims or config["season_sim.n_sims"]
    seed = config["season_sim.seed"] if seed is None else seed
    scale = uncertainty_scale(conn, config, adapter, season)
    inputs = adapter.season_inputs(season, snapshot)
    simulation = simulate(inputs, adapter.standings_rules(), adapter.playoff_format(), n_sims, seed,
                          uncertainty_scale=scale.value, grid_step=config["season_sim.grid_step"])
    return SeasonRun(
        season=season, day=day, snapshot=snapshot, model_version=model_version(config), n_sims=n_sims, seed=seed,
        scale=scale, played=int((inputs.end >= 0).sum()), scheduled=len(inputs.end), simulation=simulation,
        table=_with_names(conn, simulation.summary()),
    )


def uncertainty_scale(conn: sqlite3.Connection, config: Config, adapter: NhlAdapter, season: int) -> Scale:
    """`season_sim.uncertainty_scale`, fit on earlier complete seasons when it says "fitted".

    With no earlier season to fit on, the posterior is taken as it is (scale 1).
    """
    setting = config["season_sim.uncertainty_scale"]
    if setting != FITTED:
        if isinstance(setting, bool) or not isinstance(setting, int | float) or setting < 0:
            raise ValueError(f'season_sim.uncertainty_scale must be "{FITTED}" or a number >= 0, got {setting!r}')
        return Scale(float(setting), 0, ())
    return adapter.fits.get(  # kept between runs: core.data.fit_cache
        "uncertainty_scale", season, lambda: _fit_uncertainty_scale(conn, config, adapter, season),
        lambda scale: [scale.value, scale.checks, list(scale.seasons)],
        lambda kept: Scale(float(kept[0]), int(kept[1]), tuple(int(s) for s in kept[2])),
    )


def _fit_uncertainty_scale(conn: sqlite3.Connection, config: Config, adapter: NhlAdapter, season: int) -> Scale:
    burn_in = config["backtest.burn_in_seasons"]
    all_seasons = [row[0] for row in conn.execute("SELECT DISTINCT season FROM games ORDER BY season")]
    complete = set(complete_seasons(conn))
    past = [s for s in all_seasons[burn_in:] if s < season and s in complete]
    rules = adapter.standings_rules()
    checks = []
    for past_season in past:
        final = adapter.standings(past_season, after_regular_season(conn, config, past_season)).record.points
        days = [row[0] for row in conn.execute(
            "SELECT date FROM games WHERE season = ? AND game_type = ? ORDER BY start_ts, game_id",
            (past_season, REGULAR_SEASON))]
        for share in config["season_sim.scale_checkpoints"]:
            snapshot = Snapshot.before_day(conn, days[int(share * len(days))], config["backtest.as_of_lead_minutes"])
            points = simulate_points(
                adapter.season_inputs(past_season, snapshot), rules, config["season_sim.scale_sims"],
                config["season_sim.seed"], scales=(0.0, 1.0), grid_step=config["season_sim.grid_step"],
            )
            checks.append(SpreadCheck(final, points[0.0], points[1.0]))
    value = fit_uncertainty_scale(checks)
    return Scale(1.0 if value is None else value, len(checks), tuple(past))


@dataclass(frozen=True)
class BacktestRow:
    """One season simulated from one moment in one way, scored against how it ended."""

    season: int
    share: float  # of its regular-season games played at the moment
    variant: str  # UNCERTAINTY_VARIANTS
    scale: float
    teams: int
    outside: int  # teams whose final points fell outside the simulated 10-90% band
    squared_error: float  # sum over teams of (mean simulated - final points)^2
    brier: float  # sum over teams of (P(playoffs) - made them)^2
    log_loss: float  # sum over teams


UNCERTAINTY_VARIANTS = ("fixed", "posterior", "fitted")  # scale 0, scale 1, the scale fit on earlier seasons
_LOG_LOSS_FLOOR = 1e-4  # a simulated 0% or 100% counts as this far from certain in the log loss


@dataclass(frozen=True)
class SeasonBacktest:
    rows: list[BacktestRow]
    scales: dict[int, Scale]  # season -> the scale fit on the seasons before it
    n_sims: int


def backtest(conn: sqlite3.Connection, config: Config, n_sims: int) -> SeasonBacktest:
    """Walk-forward check of the season simulation on every complete season after the burn-in.

    Each is simulated from `season_sim.scale_checkpoints` of it with the ratings fixed, with their
    posterior as it is, and with the posterior scaled by the factor fit on the seasons before it.
    """
    adapter = NhlAdapter(conn, config)
    rules, spec = adapter.standings_rules(), adapter.playoff_format()
    fit_config = config.override({"season_sim.uncertainty_scale": FITTED})
    all_seasons = [row[0] for row in conn.execute("SELECT DISTINCT season FROM games ORDER BY season")]
    complete = set(complete_seasons(conn))
    rows, scales = [], {}
    for season in [s for s in all_seasons[config["backtest.burn_in_seasons"]:] if s in complete]:
        scales[season] = uncertainty_scale(conn, fit_config, adapter, season)
        fitted = scales[season].value
        final = adapter.standings(season, after_regular_season(conn, config, season))
        made = np.zeros(len(final.league.teams), dtype=bool)
        made[list(spec.seed(final, rules, None).bracket)] = True
        days = [row[0] for row in conn.execute(
            "SELECT date FROM games WHERE season = ? AND game_type = ? ORDER BY start_ts, game_id", (season, REGULAR_SEASON))]
        for share in config["season_sim.scale_checkpoints"]:
            snapshot = Snapshot.before_day(conn, days[int(share * len(days))], config["backtest.as_of_lead_minutes"])
            inputs = adapter.season_inputs(season, snapshot)
            for variant, scale in zip(UNCERTAINTY_VARIANTS, (0.0, 1.0, fitted)):
                simulation = simulate(inputs, rules, spec, n_sims, config["season_sim.seed"], uncertainty_scale=scale,
                                      grid_step=config["season_sim.grid_step"])
                rows.append(_score(season, share, variant, scale, simulation, final.record.points, made))
    return SeasonBacktest(rows, scales, n_sims)


def _score(
    season: int, share: float, variant: str, scale: float, simulation: Simulation, final: np.ndarray, made: np.ndarray
) -> BacktestRow:
    points = simulation.final.points
    below = (points < final).mean(axis=0) + 0.5 * (points == final).mean(axis=0)  # where the final fell, 0 to 1
    p = np.clip((simulation.series_won >= 0).mean(axis=0), _LOG_LOSS_FLOOR, 1 - _LOG_LOSS_FLOOR)
    return BacktestRow(
        season=season, share=share, variant=variant, scale=scale, teams=len(final),
        outside=int(np.sum((below < 0.1) | (below > 0.9))),
        squared_error=float(np.sum((points.mean(axis=0) - final) ** 2)),
        brier=float(np.sum((p - made) ** 2)),
        log_loss=float(-np.sum(np.where(made, np.log(p), np.log(1 - p)))),
    )


def backtest_markdown(result: SeasonBacktest, version: str) -> str:
    frame = pd.DataFrame([row.__dict__ for row in result.rows])
    seasons = sorted(result.scales)
    lines = [
        "# Season simulation backtest",
        "",
        f"model_version `{version}`. Every complete season after the burn-in ({season_label(seasons[0])} to"
        f" {season_label(seasons[-1])}), simulated {result.n_sims:,} times from its first game day and from each"
        " later checkpoint (the share of its games played), three ways: the ratings fixed, their posterior as it"
        " is, and the posterior with its spread scaled by the factor fit on the seasons before it. A calibrated"
        " 10-90% band misses 20% of teams' final points.",
        "",
        "Fitted scales: " + ", ".join(
            f"{season_label(s)} {scale.value:.2f}" + ("" if scale.checks else " (nothing earlier to fit on)")
            for s, scale in result.scales.items()) + ".",
    ]
    fitted_seasons = [s for s in seasons if result.scales[s].checks]
    for title, keep in (("All of them", seasons), ("The seasons with a scale fit on earlier ones", fitted_seasons)):
        part = frame[frame["season"].isin(keep)]
        if part.empty:
            continue
        lines += ["", f"## {title}", "",
                  "| From | Rating uncertainty | Outside 10-90% | Points RMSE | Playoffs: Brier | Log loss |",
                  "|---|---|---:|---:|---:|---:|"]
        for (share, variant), group in sorted(part.groupby(["share", "variant"]),
                                              key=lambda item: (item[0][0], UNCERTAINTY_VARIANTS.index(item[0][1]))):
            lines.append(_backtest_line(f"{share:.0%} played", variant, group))
        for variant in UNCERTAINTY_VARIANTS:
            lines.append(_backtest_line("pooled", variant, part[part["variant"] == variant]))
    return "\n".join(lines) + "\n"


def _backtest_line(start: str, variant: str, group: pd.DataFrame) -> str:
    teams = group["teams"].sum()
    return (f"| {start} | {variant} | {group['outside'].sum() / teams:.1%} | {np.sqrt(group['squared_error'].sum() / teams):.2f}"
            f" | {group['brier'].sum() / teams:.4f} | {group['log_loss'].sum() / teams:.4f} |")


def _with_names(conn: sqlite3.Connection, table: pd.DataFrame) -> pd.DataFrame:
    names = db.frame(conn, "SELECT team_id, abbrev, name FROM teams")
    return names.merge(table, on="team_id", how="right")[["abbrev", "name", *table.columns]]


# --- Reports ------------------------------------------------------------------------------------


def report_markdown(result: SeasonRun) -> str:
    table = result.table
    scale = result.scale
    if scale.checks:
        spread = (f"its spread scaled by {scale.value:.2f}, fit on {scale.checks} moments of "
                  f"{season_label(scale.seasons[0])} to {season_label(scale.seasons[-1])}")
    else:
        spread = f"its spread scaled by {scale.value:g}"
    lines = [
        f"# Season simulation: {season_label(result.season)} from {result.day}",
        "",
        f"model_version `{result.model_version}`. {result.n_sims:,} simulated seasons (seed {result.seed}):"
        f" {result.played:,} of {result.scheduled:,} regular-season games were played before"
        f" {result.snapshot.as_of}, the rest are played out by the game model, then the playoffs.",
        f"Each simulated season draws every team's rating once from the ratings' posterior, {spread}.",
        "",
        "The projected record is the mean final record in whole games: wins and overtime losses rounded,"
        " losses the rest of the schedule. Projected points are the mean, and the 10th to 90th percentile."
        " Playoff columns are the chance of reaching at least that round; Division is the chance of winning it.",
    ]
    for conference in sorted(table["conference"].unique()):
        lines += ["", f"## {conference} Conference"]
        for division in sorted(table.loc[table["conference"] == conference, "division"].unique()):
            rows = table[table["division"] == division].sort_values(["points_mean", "points"], ascending=False)
            lines += ["", f"### {division}", "",
                      "| Team | GP | W-L-OTL | Pts | Projected W-L-OTL | Projected pts | 10-90% | Playoffs | Division | "
                      + " | ".join(ROUND_NAMES) + " |",
                      "|---|---:|---|---:|---|---:|---|---:|---:|" + "---:|" * len(ROUND_NAMES)]
            for row in rows.itertuples(index=False):
                rounds = [_percent(getattr(row, f"series_{k}")) for k in range(1, len(ROUND_NAMES) + 1)]
                lines.append(
                    f"| {row.abbrev} | {row.games_played} | {row.wins}-{row.losses}-{row.ot_losses} | {row.points}"
                    f" | {projected_record(row.wins_mean, row.losses_mean, row.ot_losses_mean)}"
                    f" | {row.points_mean:.1f} | {row.points_p10:.0f}-{row.points_p90:.0f}"
                    f" | {_percent(row.playoffs)} | {_percent(getattr(row, DIVISION_TITLE))} | {' | '.join(rounds)} |"
                )
    best = table.sort_values(PRESIDENTS_TROPHY, ascending=False).head(5)
    lines += ["", "Presidents' Trophy (best record): "
              + ", ".join(f"{row.abbrev} {_percent(getattr(row, PRESIDENTS_TROPHY))}" for row in best.itertuples()), ""]
    return "\n".join(lines)


def projected_record(wins: float, losses: float, ot_losses: float) -> str:
    """A mean final record in whole games, W-L-OTL. Wins and overtime losses are rounded and losses
    take the rest of the schedule, so it adds up to the season's games and its points come within
    1.5 of the mean points (rounding each of the three would not add up)."""
    games, won, lost_late = round(wins + losses + ot_losses), round(wins), round(ot_losses)
    return f"{won}-{games - won - lost_late}-{lost_late}"


def _percent(p: float) -> str:
    if p == 0 or p == 1:
        return f"{p:.0%}"
    if p < 0.005:
        return "<1%"
    if p > 0.995:
        return ">99%"
    return f"{p:.0%}"


@dataclass(frozen=True)
class TeamStanding:
    abbrev: str
    name: str
    games_played: int
    wins: int
    losses: int
    ot_losses: int
    points: int
    points_pct: float | None  # of the points its games could have brought; None before its first game
    regulation_wins: int
    regulation_ot_wins: int
    goals_for: int
    goals_against: int


@dataclass(frozen=True)
class ConferenceStandings:
    name: str
    divisions: list[tuple[str, list[TeamStanding]]]  # each division's teams in order
    wild_card: list[TeamStanding]  # the conference's other teams in order, once each division's qualifiers are out


@dataclass(frozen=True)
class StandingsTables:
    season: int
    day: str
    played: int  # games played before `day`
    division_qualifiers: int  # the playoff places of each division (playoffs.division_qualifiers)
    wildcards: int  # and of each conference's wild-card race
    conferences: list[ConferenceStandings]


def standings_tables(conn: sqlite3.Connection, config: Config, season: int, day: str) -> StandingsTables:
    """The standings on the morning of `day`, by division, and each conference's wild-card race."""
    adapter = NhlAdapter(conn, config)
    standings = adapter.standings(season, Snapshot.before_day(conn, day, config["backtest.as_of_lead_minutes"]))
    rules = adapter.standings_rules()
    qualifiers = config["playoffs.division_qualifiers"]
    names = {row[0]: (row[1], row[2]) for row in conn.execute("SELECT team_id, abbrev, name FROM teams")}
    league, record = standings.league, standings.record

    def team(t: int) -> TeamStanding:
        games = int(record.games_played[t])
        return TeamStanding(
            *names[league.teams[t]], games, int(record.wins[t]), int(record.losses[t]), int(record.ot_losses[t]),
            int(record.points[t]), float(record.points[t]) / (rules.points_win * games) if games else None,
            int(record.regulation_wins[t]), int(record.regulation_ot_wins[t]), int(record.goals_for[t]),
            int(record.goals_against[t]),
        )

    conferences = []
    for conference in sorted(set(league.conference)):
        divisions = sorted({league.division[t] for t in league.members(conference=conference)})
        order = {d: rank(league.members(conference=conference, division=d), standings, rules, draw=sorted)
                 for d in divisions}
        placed = {t for teams in order.values() for t in teams[:qualifiers]}
        wild = rank([t for t in league.members(conference=conference) if t not in placed], standings, rules, draw=sorted)
        conferences.append(ConferenceStandings(conference, [(d, [team(t) for t in order[d]]) for d in divisions],
                                               [team(t) for t in wild]))
    return StandingsTables(season, day, int((standings.end >= 0).sum()), qualifiers,
                           config["playoffs.wildcards_per_conference"], conferences)


def _abbrevs(conn: sqlite3.Connection, standings: Standings) -> list[str]:
    names = dict(conn.execute("SELECT team_id, abbrev FROM teams").fetchall())
    return [names[team] for team in standings.league.teams]


def check_standings(conn: sqlite3.Connection, api: NhlApi, config: Config, seasons: Sequence[int] | None) -> list[Check]:
    """Phase 7 acceptance for each finished season (`seasons`, by default every complete one)."""
    adapter = NhlAdapter(conn, config)
    rules, spec = adapter.standings_rules(), adapter.playoff_format()
    checks = []
    for season in seasons or complete_seasons(conn):
        standings = adapter.standings(season, after_regular_season(conn, config, season))
        _, last_day = api.standings_window(season)
        official = api.standings(last_day)
        league = standings.league
        games = [
            standings_check.PlayoffGame(row[0], league.position(row[1]), league.position(row[2]), row[3] > row[4])
            for row in conn.execute(
                "SELECT game_id, home_id, away_id, home_score, away_score FROM games"
                " WHERE season = ? AND game_type = ? AND home_score IS NOT NULL ORDER BY game_id", (season, PLAYOFFS))
        ]
        checks += standings_check.check_season(season, standings, rules, spec, _abbrevs(conn, standings), official, games)
    return checks
