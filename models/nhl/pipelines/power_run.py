"""`nhl power`: power rankings, every team's ratings on a scale of 0 to 100.

The model's own view of a team comes first, against a league-average opponent at a neutral
site (NhlAdapter.team_strengths): offense, defense without its goaltending, and its goalies, in
log goals. They add up to the overall rating, and the score model turns that into the chance of
beating an average team. Beside them come ratings the model does not use, for context: 5v5 play
(the team's share of 5v5 xG), the power play, the penalty kill, and discipline (times
shorthanded a game).

A context rating counts some league-average games before the team's own, as many as make its
value the best guess of the team's true level: n (1 - R) / R for a full season of n games whose
value has reliability R. R comes from how well each team's odd-numbered games agree with its
even-numbered ones in the earlier seasons (the split-half correlation, stepped up to a full
season by Spearman-Brown). A power play's percentage repeats poorly from game to game, so it
counts many such games and two games cannot make it great; 5v5 play repeats well.

A score is a percentile: where the value falls among the team-seasons of every complete season
before this one, each at the end of its regular season, through a normal fit to them
(100 x Phi(z)). 50 is an average team, 90 is better than nine in ten of them, 99 among the very
best of them. Early in a season the ratings still lean on last season, so they sit nearer 50
until results pull them apart. The trend is the change in the overall score over
`power_rankings.trend_days`.
"""

import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from core.config import Config, model_version
from core.data import db
from core.data.snapshots import Snapshot
from pipelines import season_run
from sports.nhl.adapter import NhlAdapter
from sports.nhl.xg import season_label

# name: (column scored, higher is better). The first four are the model's; the rest are context.
SCORED = {
    "overall": ("net", True),
    "offense": ("offense", True),
    "defense": ("defense", True),
    "goalies": ("goalies", True),
    "five": ("five_share", True),
    "pp": ("pp_pct", True),
    "pk": ("pk_pct", True),
    "discipline": ("shorthanded", False),
}
_MOST_PRIOR_GAMES = 10_000.0  # a rating that does not repeat at all: the league average, as good as

# Each team's games of a season inside a snapshot, with the stats behind the context ratings.
_TEAM_GAMES_SQL = """
SELECT g.game_id, g.date, g.start_ts, g.season, t.team_id, t.pp_opps, t.pp_goals, t.pk_opps, t.pk_ga,
       t.xg_5v5, t.xga_5v5
FROM games g JOIN team_game_stats t ON t.game_id = g.game_id
WHERE g.season = :season AND g.home_score IS NOT NULL AND g.date < :before_date AND g.start_ts < :as_of
"""


class NoReference(ValueError):
    """No complete season before the one ranked to score it against."""


@dataclass(frozen=True)
class PowerRankings:
    season: int
    day: str
    model_version: str
    played: int  # games of the season played before `day`
    reference: tuple[int, ...]  # the complete seasons the scores are percentiles of
    prior_games: dict[str, float]  # context rating -> league-average games counted before a team's own
    trend_from: str  # the day the trend compares with
    table: pd.DataFrame  # one row per team, best first: the values and their scores


def run(conn: sqlite3.Connection, config: Config, day: str, *, season: int | None = None,
        adapter: NhlAdapter | None = None) -> PowerRankings:
    """The power rankings on the morning of `day` (its games not yet played)."""
    adapter = adapter or NhlAdapter(conn, config)
    season = season or season_run.season_of(conn, day)
    lead = config["backtest.as_of_lead_minutes"]
    reference_seasons = tuple(s for s in season_run.complete_seasons(conn) if s < season)
    if not reference_seasons:
        raise NoReference(f"no complete season before {season_label(season)} to score against")
    # The season ranked first: fitting it replays the earlier seasons in order, which the
    # adapter's goalie reads need to be quick, and leaves them cached for the reference.
    current = _raw(conn, adapter, season, Snapshot.before_day(conn, day, lead))
    reference_games = [_team_games(conn, s, season_run.after_regular_season(conn, config, s)) for s in reference_seasons]
    raw = [_raw(conn, adapter, s, season_run.after_regular_season(conn, config, s), games)
           for s, games in zip(reference_seasons, reference_games)]
    pooled = pd.concat(raw, ignore_index=True)
    league, priors = _league_rates(pooled), prior_games(pd.concat(reference_games, ignore_index=True))
    reference = _values(pooled, league, priors)

    table = _values(current, league, priors)
    for name, (column, higher) in SCORED.items():
        table[f"{name}_score"] = score(table[column], reference[column], higher_is_better=higher)
    first = conn.execute("SELECT min(date) FROM games WHERE season = ?", (season,)).fetchone()[0]
    trend_from = max((date.fromisoformat(day) - timedelta(days=config["power_rankings.trend_days"])).isoformat(), first)
    earlier = adapter.team_strengths(season, Snapshot.before_day(conn, trend_from, lead)).set_index("team_id")["net"]
    table["trend"] = table["overall_score"] - score(table["team_id"].map(earlier), reference["net"])
    names = db.frame(conn, "SELECT team_id, abbrev, name FROM teams")
    table = names.merge(table, on="team_id").sort_values("net", ascending=False, ignore_index=True)
    table.insert(0, "rank", range(1, len(table) + 1))
    played = conn.execute("SELECT count(*) FROM games WHERE season = ? AND home_score IS NOT NULL AND date < ?",
                          (season, day)).fetchone()[0]
    return PowerRankings(season, day, model_version(config), played, reference_seasons, priors, trend_from, table)


def score(values: pd.Series, reference: pd.Series, *, higher_is_better: bool = True) -> pd.Series:
    """0 to 100: the percentile of each value under a normal fit to `reference` (NaN stays NaN;
    without a spread in the reference, everything is NaN)."""
    known = reference.dropna()
    spread = known.std(ddof=1) if len(known) > 1 else 0.0
    if not spread > 0:
        return pd.Series(np.nan, index=values.index)
    z = (values - known.mean()) / spread
    return pd.Series(100 * ndtr(z if higher_is_better else -z), index=values.index)


def _team_games(conn: sqlite3.Connection, season: int, snapshot: Snapshot) -> pd.DataFrame:
    games = snapshot.read(conn, _TEAM_GAMES_SQL, season=season)
    for column in ("pp_opps", "pp_goals", "pk_opps", "pk_ga", "xg_5v5", "xga_5v5"):  # a stat never recorded is NaN
        games[column] = pd.to_numeric(games[column], errors="coerce").astype(float)
    return games


def _sums(games: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    return games.groupby(keys).agg(
        games=("game_id", "size"), pp_goals=("pp_goals", "sum"), pp_opps=("pp_opps", "sum"),
        pk_ga=("pk_ga", "sum"), pk_opps=("pk_opps", "sum"),
        xgf=("xg_5v5", lambda x: x.sum(min_count=1)), xga=("xga_5v5", lambda x: x.sum(min_count=1)),
    )


def _raw(conn: sqlite3.Connection, adapter: NhlAdapter, season: int, snapshot: Snapshot,
         games: pd.DataFrame | None = None) -> pd.DataFrame:
    """The model's strengths and the context stats' sums, one row per team."""
    strengths = adapter.team_strengths(season, snapshot)
    games = _team_games(conn, season, snapshot) if games is None else games
    frame = strengths.merge(_sums(games, ["team_id"]), left_on="team_id", right_index=True, how="left")
    frame["games"] = frame["games"].fillna(0)
    frame.loc[frame["games"] == 0, ["xgf", "xga"]] = 0.0  # no game yet: the league average; a season without xG stays NaN
    return frame.fillna({"pp_goals": 0, "pp_opps": 0, "pk_ga": 0, "pk_opps": 0})


# Context rating -> its value from summed stats (games, pp_goals, pp_opps, pk_ga, pk_opps, xgf, xga).
RATES: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
    "five_share": lambda f: f["xgf"] / (f["xgf"] + f["xga"]),
    "pp_pct": lambda f: f["pp_goals"] / f["pp_opps"],
    "pk_pct": lambda f: 1 - f["pk_ga"] / f["pk_opps"],
    "shorthanded": lambda f: f["pk_opps"] / f["games"],
}


def prior_games(games: pd.DataFrame) -> dict[str, float]:
    """For each context rating, the league-average games to count before a team's own:
    n (1 - R) / R, with n the games of a team-season and R the reliability of its full-season
    value, from the correlation of its odd-numbered and even-numbered games (Spearman-Brown)."""
    ordered = games.sort_values(["season", "team_id", "start_ts", "game_id"]).copy()
    ordered["half"] = ordered.groupby(["season", "team_id"]).cumcount() % 2
    halves = _sums(ordered, ["season", "team_id", "half"])
    n = ordered.groupby(["season", "team_id"]).size().mean()
    priors = {}
    for name, rate in RATES.items():
        paired = rate(halves).unstack("half").replace([np.inf, -np.inf], np.nan).dropna()
        varies = len(paired) > 2 and paired[0].std() > 0 and paired[1].std() > 0
        r = paired[0].corr(paired[1]) if varies else 0.0
        reliability = 2 * r / (1 + r) if r > 0 else 0.0
        priors[name] = min(n * (1 - reliability) / reliability, _MOST_PRIOR_GAMES) if reliability > 0 \
            else _MOST_PRIOR_GAMES
    return priors


def _league_rates(frames: pd.DataFrame) -> dict[str, float]:
    """League-wide rates over the reference seasons: what the context ratings are shrunk toward."""
    with_xg = frames.dropna(subset=["xgf", "xga"])
    return {
        "pp_pct": _ratio(frames["pp_goals"].sum(), frames["pp_opps"].sum()),
        "pk_pct": 1 - _ratio(frames["pk_ga"].sum(), frames["pk_opps"].sum()),
        "opportunities": _ratio(frames["pp_opps"].sum(), frames["games"].sum()),  # power plays a game: times shorthanded
        "xg": _ratio(with_xg["xgf"].sum() + with_xg["xga"].sum(), 2 * with_xg["games"].sum()),  # 5v5 xG a team-game
    }


def _ratio(part: float, whole: float) -> float:
    return float(part) / float(whole) if whole else float("nan")


def _values(frame: pd.DataFrame, league: dict[str, float], priors: dict[str, float]) -> pd.DataFrame:
    """The context ratings from their sums, each counting its prior games of league-average play first."""
    out = frame.copy()
    chances = league["opportunities"]
    pp, pk = priors["pp_pct"] * chances, priors["pk_pct"] * chances
    out["pp_pct"] = (out["pp_goals"] + pp * league["pp_pct"]) / (out["pp_opps"] + pp)
    out["pk_pct"] = 1 - (out["pk_ga"] + pk * (1 - league["pk_pct"])) / (out["pk_opps"] + pk)
    out["shorthanded"] = (out["pk_opps"] + priors["shorthanded"] * chances) / (out["games"] + priors["shorthanded"])
    xg = priors["five_share"] * league["xg"]
    out["five_share"] = (out["xgf"] + xg) / (out["xgf"] + out["xga"] + 2 * xg)
    return out


# --- Outputs ------------------------------------------------------------------------------------


def write(result: PowerRankings, outputs: Path) -> list[Path]:
    """outputs/power_rankings.md and .csv. Returns their paths."""
    outputs.mkdir(parents=True, exist_ok=True)
    paths = [outputs / "power_rankings.md", outputs / "power_rankings.csv"]
    paths[0].write_text(report_markdown(result), encoding="utf-8")
    columns = ["rank", "abbrev", "name", "team_id", *(f"{name}_score" for name in SCORED), "trend", "p_win",
               "goals_for", "goals_against", "offense", "defense", "goalies", "net", "five_share", "pp_pct", "pk_pct",
               "shorthanded", "games"]
    result.table[columns].to_csv(paths[1], index=False)
    return paths


def percent_better(log_effect: float, *, conceding: bool = False) -> float:
    """A log effect on goals as a percentage better than average: more scored, or fewer allowed."""
    return 100 * (1 - np.exp(-log_effect)) if conceding else 100 * np.expm1(log_effect)


def prior_note(priors: dict[str, float]) -> str:
    names = {"five_share": "5v5", "pp_pct": "power play", "pk_pct": "penalty kill", "shorthanded": "discipline"}
    return ", ".join(f"{names[name]} {games:,.0f}" for name, games in priors.items())


def report_markdown(result: PowerRankings) -> str:
    table, seasons = result.table, result.reference
    lines = [
        f"# Power rankings: {season_label(result.season)} before {result.day}",
        "",
        f"model_version `{result.model_version}`. {result.played:,} games of {season_label(result.season)} played."
        f" Scores run 0 to 100: the percentile of the team's value among every team-season of"
        f" {season_label(seasons[0])} to {season_label(seasons[-1])} at the end of its regular season (50 is"
        " average, 99 among the best). Overall, offense, defense and goalies are the model's ratings, and add"
        " up; 5v5, power play, penalty kill and discipline are context it does not use. Trend: the change in"
        f" the overall score since {result.trend_from}.",
        "",
        "| # | Team | Overall | Win % vs avg | Offense | Defense | Goalies | 5v5 | PP | PK | Discipline | Trend |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table.itertuples(index=False):
        scores = " | ".join(_score(getattr(row, f"{name}_score")) for name in SCORED if name != "overall")
        lines.append(f"| {row.rank} | {row.abbrev} | {_score(row.overall_score)} | {row.p_win:.1%} | {scores}"
                     f" | {row.trend:+.0f} |")
    lines += [
        "",
        "## Behind the numbers",
        "",
        "Against a league-average team at a neutral site: the goals it scores and allows a game (regulation,"
        " before empty-net goals), and how much better than average each part makes it. Defense is its skaters:"
        " its rating less the goaltending the rating has absorbed. Goalies are its likeliest starters' goals"
        " saved above expected, at the weight the model gives them. Each context value counts some"
        " league-average games before the team's own, as many as its game-to-game reliability calls for:"
        f" {prior_note(result.prior_games)}.",
        "",
        "| # | Team | Scores | Allows | Offense | Defense | Goalies | 5v5 xG share | PP % | PK % |"
        " Shorthanded a game |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in table.itertuples(index=False):
        five = "-" if pd.isna(row.five_share) else f"{row.five_share:.1%}"
        lines.append(
            f"| {row.rank} | {row.abbrev} | {row.goals_for:.2f} | {row.goals_against:.2f}"
            f" | {percent_better(row.offense):+.1f}% | {percent_better(row.defense, conceding=True):+.1f}%"
            f" | {percent_better(row.goalies, conceding=True):+.1f}% | {five} | {row.pp_pct:.1%} | {row.pk_pct:.1%}"
            f" | {row.shorthanded:.2f} |"
        )
    return "\n".join(lines) + "\n"


def _score(value: float) -> str:
    return "-" if pd.isna(value) else f"{value:.0f}"
