"""NHL ingest: schedules, results, boxscores, play-by-play and goalies into the core tables.

Sources, confirmed live on 2026-09-29:
  api-web.nhle.com/v1        season, standings-season, schedule/{date}, standings/{date},
                             gamecenter/{id}/boxscore, gamecenter/{id}/play-by-play
  api.nhle.com/stats/rest/en game (official game list), team/powerplay, team/penaltykill

Every response is cached raw (gzipped). Payloads that can no longer change (official games,
settled schedule weeks, past seasons) are served from the cache on later runs.
"""

import logging
import sqlite3
from collections import Counter
from collections.abc import Collection, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

from core.data import db
from core.data.http import CachedJsonClient, never
from core.data.store import (
    GameRow,
    GameVenueRow,
    GoalieGameRow,
    GoalieStartRow,
    ShotRow,
    TeamGameStatsRow,
    TeamRow,
    prune_unscheduled_games,
    sync_shots,
    update_rest_days,
    upsert,
)
from sports.nhl.shots import SHOOTOUT, UNBLOCKED, clock_seconds, parse_shots

log = logging.getLogger(__name__)

OFFICIAL = "OFF"  # gameState once the league has made the result official
FINISHED_STATES = frozenset({"FINAL", OFFICIAL})
ALL_ROWS = -1  # stats API `limit` value that returns every row in one response


class IngestError(RuntimeError):
    """The API returned something the ingest cannot reconcile."""


class NhlApi:
    """The NHL endpoints the model uses, each with the rule for reusing its cached payload."""

    def __init__(self, client: CachedJsonClient, web_api: str, stats_api: str, today: date) -> None:
        self.client = client
        self.web_api = web_api.rstrip("/")
        self.stats_api = stats_api.rstrip("/")
        self.today = today
        self._standings_seasons: dict[int, dict[str, Any]] | None = None

    def seasons(self) -> list[int]:
        return self.client.get_json(f"{self.web_api}/season", reuse=never)

    def standings_window(self, season: int) -> tuple[date, date]:
        """First and last dates of the season's standings (its regular season)."""
        if self._standings_seasons is None:
            payload = self.client.get_json(f"{self.web_api}/standings-season", reuse=never)
            self._standings_seasons = {entry["id"]: entry for entry in payload["seasons"]}
        entry = self._standings_seasons[season]
        return date.fromisoformat(entry["standingsStart"]), date.fromisoformat(entry["standingsEnd"])

    def schedule_week(self, start: date) -> dict[str, Any]:
        return self.client.get_json(f"{self.web_api}/schedule/{start.isoformat()}", reuse=self.week_settled)

    def standings(self, day: date) -> dict[str, Any]:
        return self.client.get_json(f"{self.web_api}/standings/{day.isoformat()}", reuse=lambda _: day < self.today)

    def boxscore(self, game_id: int) -> dict[str, Any]:
        return self.client.get_json(f"{self.web_api}/gamecenter/{game_id}/boxscore", reuse=_official)

    def play_by_play(self, game_id: int) -> dict[str, Any]:
        return self.client.get_json(f"{self.web_api}/gamecenter/{game_id}/play-by-play", reuse=_official)

    def landing(self, game_id: int) -> dict[str, Any]:
        """A game's centre page: for a game not yet played, each team's goalies (not who starts)."""
        return self.client.get_json(f"{self.web_api}/gamecenter/{game_id}/landing", reuse=_official)

    def official_games(self, season: int, settled: bool) -> list[dict[str, Any]]:
        """The league's game list for the season, every game type."""
        params = {"cayenneExp": f"season={season}"}
        return self.client.get_json(f"{self.stats_api}/game", params, reuse=lambda _: settled)["data"]

    def team_game_report(self, report: str, season: int, game_type: int, settled: bool) -> list[dict[str, Any]]:
        """One row per team per game from a stats API team report (e.g. powerplay)."""
        params = {
            "isAggregate": "false",
            "isGame": "true",
            "start": 0,
            "limit": ALL_ROWS,
            "cayenneExp": f"seasonId={season} and gameTypeId={game_type}",
        }
        return self.client.get_json(f"{self.stats_api}/team/{report}", params, reuse=lambda _: settled)["data"]

    def week_settled(self, payload: dict[str, Any]) -> bool:
        """A schedule week can no longer change once it is over and every game in it is official."""
        days = payload["gameWeek"]
        return (
            bool(days)
            and date.fromisoformat(days[-1]["date"]) < self.today
            and all(game["gameState"] == OFFICIAL for day in days for game in day["games"])
        )


def _official(payload: dict[str, Any]) -> bool:
    return payload.get("gameState") == OFFICIAL


# --- Parsing: pure functions from API payloads to typed values --------------------------------


@dataclass(frozen=True)
class ScheduledGame:
    game: GameRow
    state: str
    home: TeamRow
    away: TeamRow
    venue: GameVenueRow

    @property
    def finished(self) -> bool:
        return self.state in FINISHED_STATES


@dataclass(frozen=True)
class GoalieLine:
    team_id: int
    goalie_id: int
    starter: bool
    toi: int  # seconds
    shots_against: int
    goals_against: int


@dataclass(frozen=True)
class Boxscore:
    game_id: int
    state: str
    home_id: int
    away_id: int
    score: dict[int, int]  # final score, including the shootout winner's goal
    shots: dict[int, int]
    end_type: str | None
    goalies: tuple[GoalieLine, ...]


@dataclass(frozen=True)
class PlayByPlay:
    goals: Counter[int]  # outside the shootout
    empty_net_goals: Counter[int]
    first_goalie: dict[int, int]  # defending team -> first goalie seen in its net
    shots: tuple[ShotRow, ...]  # unblocked attempts outside the shootout


@dataclass(frozen=True)
class SpecialTeams:
    pp_opps: int | None
    pp_goals: int | None
    pk_opps: int | None
    pk_ga: int | None


def parse_schedule_week(payload: dict[str, Any], season: int, game_types: Collection[int]) -> list[ScheduledGame]:
    """The week's scheduled (not postponed or cancelled) games of `season` and `game_types`."""
    return [
        _scheduled_game(day["date"], game)
        for day in payload["gameWeek"]
        for game in day["games"]
        if game["season"] == season and game["gameType"] in game_types and game["gameScheduleState"] == "OK"
    ]


def _scheduled_game(day: str, game: dict[str, Any]) -> ScheduledGame:
    finished = game["gameState"] in FINISHED_STATES
    home, away = game["homeTeam"], game["awayTeam"]
    row = GameRow(
        game_id=game["id"],
        season=game["season"],
        game_type=game["gameType"],
        date=day,
        start_ts=db.format_ts(datetime.fromisoformat(game["startTimeUTC"])),
        home_id=home["id"],
        away_id=away["id"],
        home_score=home["score"] if finished else None,
        away_score=away["score"] if finished else None,
        end_type=game["gameOutcome"]["lastPeriodType"] if finished else None,
    )
    venue = GameVenueRow(
        game_id=game["id"],
        utc_offset_min=_offset_minutes(game.get("venueUTCOffset")),
        eastern_utc_offset_min=_offset_minutes(game.get("easternUTCOffset")),
        neutral_site=None if game.get("neutralSite") is None else int(game["neutralSite"]),
    )
    return ScheduledGame(row, game["gameState"], _schedule_team(home), _schedule_team(away), venue)


def _offset_minutes(offset: str | None) -> int | None:
    """'-04:00' -> -240: a UTC offset as minutes east of UTC."""
    if offset is None:
        return None
    hours, minutes = offset.split(":")
    sign = -1 if hours.startswith("-") else 1
    return sign * (abs(int(hours)) * 60 + int(minutes))


def _schedule_team(team: dict[str, Any]) -> TeamRow:
    # Placeholder name until standings supply the full one ("Utah" + "Utah Hockey Club" must not double up).
    place, common = team["placeName"]["default"], team["commonName"]["default"]
    name = common if common.startswith(place) else f"{place} {common}"
    return TeamRow(team["id"], team["abbrev"], name, division=None, conference=None)


def parse_standings(payload: dict[str, Any], season: int) -> dict[str, tuple[str, str, str]]:
    """abbrev -> (full name, division, conference) for teams in `season`'s standings."""
    return {
        row["teamAbbrev"]["default"]: (row["teamName"]["default"], row["divisionName"], row["conferenceName"])
        for row in payload["standings"]
        if row["seasonId"] == season
    }


def parse_goalie_names(landing: dict[str, Any]) -> dict[int, str]:
    """goalie id -> name, for the goalies a game centre page lists for either team."""
    comparison = landing.get("matchup", {}).get("goalieComparison", {})
    return {
        int(goalie["playerId"]): goalie["name"]["default"]
        for side in ("homeTeam", "awayTeam")
        for goalie in comparison.get(side, {}).get("leaders", [])
    }


def parse_goalie_roster(landing: dict[str, Any]) -> dict[int, list[int]]:
    """team id -> the goalies a game centre page lists for it (a team with none listed is left out)."""
    comparison = landing.get("matchup", {}).get("goalieComparison", {})
    roster = {}
    for side in ("homeTeam", "awayTeam"):
        goalies = [int(goalie["playerId"]) for goalie in comparison.get(side, {}).get("leaders", [])]
        if goalies:
            roster[int(landing[side]["id"])] = goalies
    return roster


def parse_boxscore(payload: dict[str, Any]) -> Boxscore:
    home, away = payload["homeTeam"], payload["awayTeam"]
    stats = payload.get("playerByGameStats", {})
    goalies = tuple(
        _goalie_line(team["id"], goalie)
        for side, team in (("homeTeam", home), ("awayTeam", away))
        for goalie in stats.get(side, {}).get("goalies", [])
    )
    return Boxscore(
        game_id=payload["id"],
        state=payload["gameState"],
        home_id=home["id"],
        away_id=away["id"],
        score={home["id"]: home["score"], away["id"]: away["score"]},
        shots={home["id"]: home["sog"], away["id"]: away["sog"]},
        end_type=payload.get("gameOutcome", {}).get("lastPeriodType"),
        goalies=goalies,
    )


def _goalie_line(team_id: int, goalie: dict[str, Any]) -> GoalieLine:
    return GoalieLine(
        team_id=team_id,
        goalie_id=goalie["playerId"],
        starter=bool(goalie.get("starter", False)),
        toi=clock_seconds(goalie["toi"]),
        shots_against=goalie["shotsAgainst"],
        goals_against=goalie["goalsAgainst"],
    )


def parse_play_by_play(payload: dict[str, Any]) -> PlayByPlay:
    home_id, away_id = payload["homeTeam"]["id"], payload["awayTeam"]["id"]
    goals: Counter[int] = Counter()
    empty_net: Counter[int] = Counter()
    first_goalie: dict[int, int] = {}
    for play in sorted(payload["plays"], key=lambda play: play["sortOrder"]):
        if play["typeDescKey"] not in UNBLOCKED or play["periodDescriptor"]["periodType"] == SHOOTOUT:
            continue
        details = play["details"]
        shooter = details["eventOwnerTeamId"]
        goalie = details.get("goalieInNetId")
        if goalie is not None:
            first_goalie.setdefault(away_id if shooter == home_id else home_id, goalie)
        if play["typeDescKey"] == "goal":
            goals[shooter] += 1
            if goalie is None:
                empty_net[shooter] += 1
    return PlayByPlay(goals, empty_net, first_goalie, tuple(parse_shots(payload)))


def parse_special_teams(
    powerplay: Sequence[dict[str, Any]], penalty_kill: Sequence[dict[str, Any]]
) -> dict[tuple[int, int], SpecialTeams]:
    """(game_id, team_id) -> power-play and penalty-kill counts."""
    pp = {(row["gameId"], row["teamId"]): (row["ppOpportunities"], row["powerPlayGoalsFor"]) for row in powerplay}
    pk = {(row["gameId"], row["teamId"]): (row["timesShorthanded"], row["ppGoalsAgainst"]) for row in penalty_kill}
    return {key: SpecialTeams(*pp[key], *pk[key]) for key in pp.keys() & pk.keys()}


def goals_excluding_shootout(box: Boxscore) -> dict[int, int]:
    goals = dict(box.score)
    if box.end_type == SHOOTOUT:
        winner = max(goals, key=goals.__getitem__)
        goals[winner] -= 1
    return goals


def actual_starters(box: Boxscore, pbp: PlayByPlay) -> dict[int, int]:
    """Each team's starting goalie: the boxscore's starter flag, else the first goalie in net."""
    starters = {}
    for team_id in (box.home_id, box.away_id):
        flagged = [line.goalie_id for line in box.goalies if line.team_id == team_id and line.starter]
        if len(flagged) == 1:
            starters[team_id] = flagged[0]
        elif team_id in pbp.first_goalie:
            starters[team_id] = pbp.first_goalie[team_id]
    return starters


@dataclass(frozen=True)
class GameRecords:
    stats: list[TeamGameStatsRow]
    goalies: list[GoalieGameRow]
    starts: list[GoalieStartRow]
    shots: list[ShotRow]


def game_records(
    game: GameRow, box: Boxscore, pbp: PlayByPlay, special: dict[tuple[int, int], SpecialTeams]
) -> GameRecords:
    """team_game_stats, goalie_games, actual-starter and shot rows for one finished game."""
    goals = goals_excluding_shootout(box)
    starters = actual_starters(box, pbp)
    stats = [_team_stats(game.game_id, team_id, goals, box, special) for team_id in (box.home_id, box.away_id)]
    goalies = [
        GoalieGameRow(game.game_id, line.team_id, line.goalie_id, int(starters.get(line.team_id) == line.goalie_id),
                      line.toi, line.shots_against, line.goals_against)
        for line in box.goalies
        if line.toi > 0
    ]
    # The actual starter is certain only at puck drop; backtests use it anyway (flagged as mild leakage).
    starts = [
        GoalieStartRow(game.game_id, team_id, goalie_id, "actual", game.start_ts)
        for team_id, goalie_id in starters.items()
    ]
    return GameRecords(stats, goalies, starts, list(pbp.shots))


def _team_stats(
    game_id: int, team_id: int, goals: dict[int, int], box: Boxscore, special: dict[tuple[int, int], SpecialTeams]
) -> TeamGameStatsRow:
    teams = special.get((game_id, team_id), SpecialTeams(None, None, None, None))
    return TeamGameStatsRow(
        game_id, team_id, goals[team_id], box.shots[team_id], teams.pp_opps, teams.pp_goals, teams.pk_opps, teams.pk_ga
    )


# --- Orchestration --------------------------------------------------------------------------


@dataclass
class SeasonResult:
    season: int
    scheduled: int = 0
    finished: int = 0
    pruned: list[int] = field(default_factory=list)
    kept_unscheduled: list[int] = field(default_factory=list)
    failed: dict[int, str] = field(default_factory=dict)


def season_schedule(api: NhlApi, season: int, game_types: Collection[int]) -> list[ScheduledGame]:
    """Every scheduled game of `season`, from opening night through the last playoff date."""
    standings_start, _ = api.standings_window(season)
    first = api.schedule_week(standings_start)
    day = date.fromisoformat(first["regularSeasonStartDate"])
    last_day = date.fromisoformat(first["playoffEndDate"])
    week = first if day == standings_start else api.schedule_week(day)
    games: dict[int, ScheduledGame] = {}
    while True:
        for scheduled in parse_schedule_week(week, season, game_types):
            previous = games.setdefault(scheduled.game.game_id, scheduled)
            if previous != scheduled:
                raise IngestError(f"game {scheduled.game.game_id} is listed twice with different details")
        following = date.fromisoformat(week["nextStartDate"]) if week.get("nextStartDate") else last_day + timedelta(1)
        if following <= day:
            raise IngestError(f"schedule for {day} points back to {following}")
        if following > last_day:
            break
        day = following
        week = api.schedule_week(day)
    return sorted(games.values(), key=lambda scheduled: (scheduled.game.start_ts, scheduled.game.game_id))


def season_teams(api: NhlApi, season: int, schedule: Sequence[ScheduledGame]) -> list[TeamRow]:
    """The season's teams, named and aligned by the season's standings where it lists them."""
    teams = {team.team_id: team for scheduled in schedule for team in (scheduled.home, scheduled.away)}
    start, end = api.standings_window(season)
    standings = parse_standings(api.standings(min(max(api.today, start), end)), season)
    rows = []
    for team in teams.values():
        name, division, conference = standings.get(team.abbrev, (team.name, None, None))
        rows.append(TeamRow(team.team_id, team.abbrev, name, division, conference))
    return rows


def season_special_teams(
    api: NhlApi, season: int, game_types: Collection[int], settled: bool
) -> dict[tuple[int, int], SpecialTeams]:
    special: dict[tuple[int, int], SpecialTeams] = {}
    for game_type in game_types:
        special |= parse_special_teams(
            api.team_game_report("powerplay", season, game_type, settled),
            api.team_game_report("penaltykill", season, game_type, settled),
        )
    return special


def fetch_game_details(
    api: NhlApi, games: Sequence[ScheduledGame], workers: int, progress_every: int
) -> Iterator[tuple[ScheduledGame, tuple[Boxscore, PlayByPlay] | Exception]]:
    """Boxscore and play-by-play for each game, downloaded concurrently; failures are yielded."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_game_detail, api, scheduled.game.game_id): scheduled for scheduled in games}
        for done, future in enumerate(as_completed(futures), start=1):
            try:
                outcome: tuple[Boxscore, PlayByPlay] | Exception = future.result()
            except Exception as error:  # reported per game by the caller, never dropped
                outcome = error
            yield futures[future], outcome
            if done % progress_every == 0 or done == len(futures):
                log.info("  game details %d/%d", done, len(futures))


def _game_detail(api: NhlApi, game_id: int) -> tuple[Boxscore, PlayByPlay]:
    return parse_boxscore(api.boxscore(game_id)), parse_play_by_play(api.play_by_play(game_id))


def ingest_season(
    conn: sqlite3.Connection,
    api: NhlApi,
    season: int,
    *,
    game_types: Collection[int],
    settled: bool,
    workers: int,
    progress_every: int,
) -> SeasonResult:
    """Load one season's teams, games, venues, team stats, goalie games, actual starters and shots."""
    schedule = season_schedule(api, season, game_types)
    result = SeasonResult(season, scheduled=len(schedule))
    log.info("%d: %d scheduled games", season, len(schedule))
    with db.transaction(conn):
        upsert(conn, season_teams(api, season, schedule))
        upsert(conn, [scheduled.game for scheduled in schedule])
        upsert(conn, [scheduled.venue for scheduled in schedule])
        result.pruned, result.kept_unscheduled = prune_unscheduled_games(
            conn, season, game_types, {scheduled.game.game_id for scheduled in schedule}
        )

    finished = [scheduled for scheduled in schedule if scheduled.finished]
    special = season_special_teams(api, season, game_types, settled)
    stats, goalies, starts = [], [], []
    shots: dict[int, list[ShotRow]] = {}
    for scheduled, outcome in fetch_game_details(api, finished, workers, progress_every):
        if isinstance(outcome, Exception):
            result.failed[scheduled.game.game_id] = repr(outcome)
            continue
        try:
            records = game_records(scheduled.game, *outcome, special)
        except (KeyError, ValueError) as error:
            result.failed[scheduled.game.game_id] = repr(error)
            continue
        stats += records.stats
        goalies += records.goalies
        starts += records.starts
        shots[scheduled.game.game_id] = records.shots
    result.finished = len(finished) - len(result.failed)
    with db.transaction(conn):
        upsert(conn, stats)
        upsert(conn, goalies)
        upsert(conn, starts)
        sync_shots(conn, shots)
        update_rest_days(conn, season)
    return result


def seasons_from(api: NhlApi, first_season: int) -> list[int]:
    """Every season from `first_season` through the current one."""
    return [season for season in api.seasons() if season >= first_season]
