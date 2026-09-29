"""Phase 1 acceptance: ingested games match the official schedule and the boxscores.

Acceptance checks (must hold for 100% of games):
  * game ids per game type equal the league's official game list (stats API),
  * the games with results are exactly the official list's final games,
  * every finished game's score and end type equal its boxscore, and its teams and score
    equal the official list's.
Structure and data-quality checks:
  * every team plays the same number of regular-season games,
  * the playoffs form a single-elimination bracket of best-of-N series,
  * team goals match the play-by-play; goalie goals against plus empty-net goals add up,
  * exactly one starter per team; power-play and penalty-kill counts exist and mirror.
"""

import sqlite3
from collections import Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from sports.nhl.ingest import Boxscore, NhlApi, PlayByPlay, goals_excluding_shootout, parse_boxscore, parse_play_by_play

REGULAR_SEASON, PLAYOFFS = 2, 3
FINAL_STATE_IDS = frozenset({6, 7})  # stats API gameStateId: final, official
NORMAL_SCHEDULE_STATE = 1  # stats API gameScheduleStateId of a normally scheduled game
_EXAMPLES = 5  # offending ids shown per failed check (display only)

Games = Mapping[int, sqlite3.Row]
Details = Mapping[int, tuple[Boxscore, PlayByPlay]]
TeamGame = tuple[int, int, int]  # game_id, team_id, opponent_id


@dataclass(frozen=True)
class Check:
    season: int
    name: str
    passed: bool
    detail: str
    acceptance: bool  # a Phase 1 acceptance criterion, rather than a data-quality check


def verify_season(
    conn: sqlite3.Connection,
    api: NhlApi,
    season: int,
    *,
    game_types: Collection[int],
    settled: bool,
    series_best_of: int,
) -> list[Check]:
    official = [row for row in api.official_games(season, settled) if row["gameType"] in game_types]
    games = {row["game_id"]: row for row in conn.execute("SELECT * FROM games WHERE season = ?", (season,))}
    finished = {game_id: game for game_id, game in games.items() if game["home_score"] is not None}
    details = {game_id: _details(api, game_id) for game_id in sorted(finished)}

    checks = [_game_id_check(season, game_type, official, games) for game_type in sorted(game_types)]
    checks += [
        _finished_check(season, official, finished),
        _boxscore_score_check(season, finished, details),
        _official_score_check(season, official, finished),
    ]
    if REGULAR_SEASON in game_types:
        checks.append(_balance_check(season, games))
    if PLAYOFFS in game_types:
        checks.append(_bracket_check(season, finished, series_best_of, complete=settled))
    return checks + _quality_checks(conn, season, finished, details)


def _details(api: NhlApi, game_id: int) -> tuple[Boxscore, PlayByPlay]:
    return parse_boxscore(api.boxscore(game_id)), parse_play_by_play(api.play_by_play(game_id))


# --- Acceptance ---------------------------------------------------------------------------------


def _counted(row: Mapping[str, Any], game_type: int) -> bool:
    """Official rows that belong in `games`: scheduled regular-season games, played playoff games."""
    if game_type == PLAYOFFS:
        return row["gameStateId"] in FINAL_STATE_IDS
    return row["gameScheduleStateId"] == NORMAL_SCHEDULE_STATE


def _game_id_check(season: int, game_type: int, official: Iterable[Mapping[str, Any]], games: Games) -> Check:
    expected = {row["id"] for row in official if row["gameType"] == game_type and _counted(row, game_type)}
    actual = {
        game_id
        for game_id, game in games.items()
        if game["game_type"] == game_type and (game_type != PLAYOFFS or game["home_score"] is not None)
    }
    label = "regular-season game ids" if game_type == REGULAR_SEASON else "played playoff game ids"
    detail = f"{len(actual)} ingested vs {len(expected)} official" + _diff(expected, actual)
    return Check(season, label, expected == actual, detail, acceptance=True)


def _finished_check(season: int, official: Iterable[Mapping[str, Any]], finished: Games) -> Check:
    expected = {row["id"] for row in official if row["gameStateId"] in FINAL_STATE_IDS}
    detail = f"{len(finished)} with results vs {len(expected)} final" + _diff(expected, set(finished))
    return Check(season, "games with results", expected == set(finished), detail, acceptance=True)


def _boxscore_score_check(season: int, finished: Games, details: Details) -> Check:
    bad = [game_id for game_id, game in finished.items() if _result(game) != _box_result(game, details[game_id][0])]
    return _count_check(season, "scores vs boxscores", len(finished), bad, acceptance=True)


def _result(game: sqlite3.Row) -> tuple[Any, ...]:
    return game["home_score"], game["away_score"], game["end_type"]


def _box_result(game: sqlite3.Row, box: Boxscore) -> tuple[Any, ...]:
    return box.score.get(game["home_id"]), box.score.get(game["away_id"]), box.end_type


def _official_score_check(season: int, official: Iterable[Mapping[str, Any]], finished: Games) -> Check:
    final = {row["id"]: row for row in official if row["gameStateId"] in FINAL_STATE_IDS}
    compared = [game_id for game_id in finished if game_id in final]
    bad = [game_id for game_id in compared if _teams_and_score(finished[game_id]) != _official_teams_and_score(final[game_id])]
    return _count_check(season, "teams and scores vs official list", len(compared), bad, acceptance=True)


def _teams_and_score(game: sqlite3.Row) -> tuple[Any, ...]:
    return game["home_id"], game["away_id"], game["home_score"], game["away_score"]


def _official_teams_and_score(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return row["homeTeamId"], row["visitingTeamId"], row["homeScore"], row["visitingScore"]


# --- Structure ----------------------------------------------------------------------------------


def _balance_check(season: int, games: Games) -> Check:
    appearances: Counter[int] = Counter()
    for game in games.values():
        if game["game_type"] == REGULAR_SEASON:
            appearances.update((game["home_id"], game["away_id"]))
    counts = sorted(set(appearances.values()))
    if len(counts) == 1:
        detail = f"{len(appearances)} teams x {counts[0]} games"
    else:
        detail = f"uneven: {dict(appearances)}" if counts else "no regular-season games"
    return Check(season, "regular-season games per team", len(counts) == 1, detail, acceptance=False)


def _bracket_check(season: int, finished: Games, best_of: int, complete: bool) -> Check:
    playoff = [
        (game["home_id"], game["away_id"], game["home_score"], game["away_score"])
        for game in finished.values()
        if game["game_type"] == PLAYOFFS
    ]
    problems = bracket_problems(playoff, best_of, complete)
    series = len({frozenset(game[:2]) for game in playoff})
    detail = "; ".join(problems) if problems else f"{series} series, {len(playoff)} games"
    return Check(season, "playoff bracket", not problems, detail, acceptance=False)


def bracket_problems(games: Iterable[tuple[int, int, int, int]], best_of: int, complete: bool) -> list[str]:
    """Problems with a single-elimination bracket of best-of series.

    `games` are (home_id, away_id, home_score, away_score). In a complete bracket every series
    is decided and every team except the champion is eliminated exactly once.
    """
    wins_needed = best_of // 2 + 1
    series: dict[frozenset[int], Counter[int]] = defaultdict(Counter)
    for home, away, home_score, away_score in games:
        series[frozenset((home, away))][home if home_score > away_score else away] += 1
    problems = []
    eliminated: Counter[int] = Counter()
    for pair, wins in series.items():
        played, most = sum(wins.values()), max(wins.values())
        if most > wins_needed or played > best_of:
            problems.append(f"series {sorted(pair)} has {played} games and wins {dict(wins)}")
        elif most == wins_needed:
            eliminated.update(team for team in pair if wins[team] < wins_needed)
        elif complete:
            problems.append(f"series {sorted(pair)} undecided: wins {dict(wins)}")
    teams = set().union(*series)
    if complete and series:
        if any(count > 1 for count in eliminated.values()):
            problems.append("a team was eliminated more than once")
        if len(teams - set(eliminated)) != 1 or len(series) != len(teams) - 1:
            problems.append(f"{len(series)} series among {len(teams)} teams is not one bracket")
    return problems


# --- Data quality -------------------------------------------------------------------------------


@dataclass(frozen=True)
class _SeasonRows:
    stats: dict[tuple[int, int], sqlite3.Row]
    goalies: dict[tuple[int, int], sqlite3.Row]  # per team-game: summed goals against, starter count
    starts: Counter[tuple[int, int]]  # per team-game: actual goalie_starts rows


def _season_rows(conn: sqlite3.Connection, season: int) -> _SeasonRows:
    stats = conn.execute(
        "SELECT s.* FROM team_game_stats s JOIN games g USING (game_id) WHERE g.season = ?", (season,)
    )
    goalies = conn.execute(
        "SELECT game_id, team_id, sum(goals_against) AS ga, sum(started) AS starters"
        " FROM goalie_games JOIN games USING (game_id) WHERE season = ? GROUP BY game_id, team_id",
        (season,),
    )
    starts = conn.execute(
        "SELECT game_id, team_id FROM goalie_starts JOIN games USING (game_id)"
        " WHERE season = ? AND status = 'actual'",
        (season,),
    )
    return _SeasonRows(
        stats={(row["game_id"], row["team_id"]): row for row in stats},
        goalies={(row["game_id"], row["team_id"]): row for row in goalies},
        starts=Counter((row["game_id"], row["team_id"]) for row in starts),
    )


def _quality_checks(conn: sqlite3.Connection, season: int, finished: Games, details: Details) -> list[Check]:
    rows = _season_rows(conn, season)
    team_games = [
        (game_id, team, opponent)
        for game_id, game in finished.items()
        for team, opponent in ((game["home_id"], game["away_id"]), (game["away_id"], game["home_id"]))
    ]

    def failing(predicate: Callable[[TeamGame, _SeasonRows, Details], bool]) -> list[TeamGame]:
        return [team_game for team_game in team_games if not predicate(team_game, rows, details)]

    total = len(team_games)
    return [
        _count_check(season, "team stats rows present", total, failing(_has_stats)),
        _count_check(season, "goals vs play-by-play", total, failing(_goals_match_pbp)),
        _count_check(season, "goalie GA + empty-net goals", total, failing(_goalie_goals_add_up)),
        _count_check(season, "one actual starter per team", total, failing(_one_starter)),
        _count_check(season, "special teams present", total, failing(_special_teams_present)),
        _count_check(season, "PP vs opponent PK mirror", total, failing(_special_teams_mirror)),
    ]


def _has_stats(team_game: TeamGame, rows: _SeasonRows, details: Details) -> bool:
    return team_game[:2] in rows.stats


def _goals_match_pbp(team_game: TeamGame, rows: _SeasonRows, details: Details) -> bool:
    game_id, team, _ = team_game
    return _has_stats(team_game, rows, details) and rows.stats[game_id, team]["goals"] == details[game_id][1].goals[team]


def _goalie_goals_add_up(team_game: TeamGame, rows: _SeasonRows, details: Details) -> bool:
    """Goals charged to a team's goalies = opponent's non-shootout goals minus its empty-net goals."""
    game_id, team, opponent = team_game
    box, pbp = details[game_id]
    charged = goals_excluding_shootout(box)[opponent] - pbp.empty_net_goals[opponent]
    return (game_id, team) in rows.goalies and rows.goalies[game_id, team]["ga"] == charged


def _one_starter(team_game: TeamGame, rows: _SeasonRows, details: Details) -> bool:
    key = team_game[:2]
    return rows.starts[key] == 1 and key in rows.goalies and rows.goalies[key]["starters"] == 1


def _special_teams_present(team_game: TeamGame, rows: _SeasonRows, details: Details) -> bool:
    key = team_game[:2]
    return key in rows.stats and rows.stats[key]["pp_opps"] is not None and rows.stats[key]["pk_opps"] is not None


def _special_teams_mirror(team_game: TeamGame, rows: _SeasonRows, details: Details) -> bool:
    game_id, team, opponent = team_game
    ours, theirs = rows.stats.get((game_id, team)), rows.stats.get((game_id, opponent))
    return (
        ours is not None
        and theirs is not None
        and (ours["pp_opps"], ours["pp_goals"]) == (theirs["pk_opps"], theirs["pk_ga"])
    )


# --- Formatting ---------------------------------------------------------------------------------


def _count_check(season: int, name: str, total: int, bad: list[Any], acceptance: bool = False) -> Check:
    detail = f"{total - len(bad)}/{total} ok"
    if bad:
        detail += ", e.g. " + ", ".join(map(str, sorted(bad)[:_EXAMPLES]))
    return Check(season, name, not bad, detail, acceptance)


def _diff(expected: set[int], actual: set[int]) -> str:
    missing, extra = sorted(expected - actual), sorted(actual - expected)
    parts = [f"missing {len(missing)} e.g. {missing[:_EXAMPLES]}"] if missing else []
    parts += [f"extra {len(extra)} e.g. {extra[:_EXAMPLES]}"] if extra else []
    return "; " + "; ".join(parts) if parts else ""
