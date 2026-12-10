"""NHL payload parsing and assembly, on trimmed real API responses (tests/fixtures/nhl)."""

import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from core.data.store import GameRow, GameVenueRow, GoalieStartRow, TeamGameStatsRow
from sports.nhl.ingest import (
    GoalieLine,
    IngestError,
    NhlApi,
    SpecialTeams,
    actual_starters,
    game_records,
    goals_excluding_shootout,
    parse_boxscore,
    parse_play_by_play,
    parse_schedule_week,
    parse_special_teams,
    parse_standings,
    season_schedule,
)

FIXTURES = Path(__file__).parent / "fixtures" / "nhl"
SEASON = 20212022
PIT, TBL, EDM, VAN = 5, 14, 22, 23
VASILEVSKIY, JARRY = 8476883, 8477465


def fixture(name: str) -> Any:
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def test_schedule_week_yields_the_seasons_scheduled_games() -> None:
    week = fixture("schedule_2021-10-12")
    games = parse_schedule_week(week, SEASON, {2, 3})
    assert len(games) == sum(len(day["games"]) for day in week["gameWeek"])
    opener = games[0]
    assert opener.game == GameRow(2021020001, SEASON, 2, "2021-10-12", "2021-10-12T23:30:00Z", TBL, PIT, 2, 6, "REG")
    assert (opener.home.abbrev, opener.home.name) == ("TBL", "Tampa Bay Lightning")


def test_schedule_week_gives_each_games_venue() -> None:
    games = parse_schedule_week(fixture("schedule_2021-10-12"), SEASON, {2, 3})
    # Tampa is on Eastern time; the second game is in Las Vegas, three hours behind it.
    assert games[0].venue == GameVenueRow(2021020001, -240, -240, 0)
    assert games[1].venue == GameVenueRow(2021020002, -420, -240, 0)


def test_venue_fields_the_schedule_omits_stay_unknown() -> None:
    week = fixture("schedule_2021-10-12")
    opener = week["gameWeek"][0]["games"][0]
    opener["venueUTCOffset"] = "+05:30"
    del opener["easternUTCOffset"], opener["neutralSite"]
    assert parse_schedule_week(week, SEASON, {2})[0].venue == GameVenueRow(2021020001, 330, None, None)


def test_schedule_week_skips_other_game_types_seasons_and_postponed_games() -> None:
    week = fixture("schedule_2021-10-12")
    first_day = week["gameWeek"][0]["games"]
    first_day[0]["gameType"] = 1
    first_day[1]["gameScheduleState"] = "PPD"
    kept = {scheduled.game.game_id for scheduled in parse_schedule_week(week, SEASON, {2, 3})}
    assert first_day[0]["id"] not in kept
    assert first_day[1]["id"] not in kept
    assert parse_schedule_week(week, 20222023, {2, 3}) == []


def test_unfinished_games_have_no_result() -> None:
    week = fixture("schedule_2021-10-12")
    week["gameWeek"][0]["games"][0]["gameState"] = "FUT"
    opener = parse_schedule_week(week, SEASON, {2})[0]
    assert not opener.finished
    assert (opener.game.home_score, opener.game.away_score, opener.game.end_type) == (None, None, None)


def test_placeholder_team_name_does_not_repeat_the_place() -> None:
    week = fixture("schedule_2021-10-12")
    home = week["gameWeek"][0]["games"][0]["homeTeam"]
    home["placeName"], home["commonName"] = {"default": "Utah"}, {"default": "Utah Hockey Club"}
    assert parse_schedule_week(week, SEASON, {2})[0].home.name == "Utah Hockey Club"


def test_week_is_settled_only_when_over_and_official() -> None:
    week = fixture("schedule_2021-10-12")
    last_day = date.fromisoformat(week["gameWeek"][-1]["date"])
    assert NhlApi(None, "", "", today=date(2026, 9, 29)).week_settled(week)  # type: ignore[arg-type]
    assert not NhlApi(None, "", "", today=last_day).week_settled(week)  # type: ignore[arg-type]
    week["gameWeek"][0]["games"][0]["gameState"] = "FINAL"
    assert not NhlApi(None, "", "", today=date(2026, 9, 29)).week_settled(week)  # type: ignore[arg-type]


def test_boxscore_scores_shots_and_goalies() -> None:
    box = parse_boxscore(fixture("boxscore_2021020001"))
    assert box.score == {TBL: 2, PIT: 6}
    assert box.shots == {TBL: 28, PIT: 35}
    assert box.end_type == "REG"
    assert GoalieLine(TBL, VASILEVSKIY, True, 57 * 60 + 54, 32, 3) in box.goalies


def test_play_by_play_counts_goals_and_empty_net_goals() -> None:
    pbp = parse_play_by_play(fixture("pbp_2021020001"))
    assert pbp.goals == {PIT: 6, TBL: 2}
    assert pbp.empty_net_goals == {PIT: 3}  # TBL pulled Vasilevskiy late
    assert pbp.first_goalie == {TBL: VASILEVSKIY, PIT: JARRY}


def test_shootout_goals_are_not_goals() -> None:
    box = parse_boxscore(fixture("boxscore_2021020006"))
    pbp = parse_play_by_play(fixture("pbp_2021020006"))
    assert box.end_type == "SO"
    assert box.score == {EDM: 3, VAN: 2}  # the official score credits the shootout winner
    assert goals_excluding_shootout(box) == {EDM: 2, VAN: 2} == dict(pbp.goals)


def test_game_records() -> None:
    game = parse_schedule_week(fixture("schedule_2021-10-12"), SEASON, {2})[0].game
    box, pbp = parse_boxscore(fixture("boxscore_2021020001")), parse_play_by_play(fixture("pbp_2021020001"))
    special = {(game.game_id, TBL): SpecialTeams(1, 0, 2, 0), (game.game_id, PIT): SpecialTeams(2, 0, 1, 0)}
    records = game_records(game, box, pbp, special)
    assert records.stats == [
        TeamGameStatsRow(game.game_id, TBL, 2, 28, 1, 0, 2, 0),
        TeamGameStatsRow(game.game_id, PIT, 6, 35, 2, 0, 1, 0),
    ]
    # Backups who never played (00:00) get no goalie_games row.
    assert {(row.team_id, row.goalie_id, row.started) for row in records.goalies} == {(TBL, VASILEVSKIY, 1), (PIT, JARRY, 1)}
    assert records.starts == [
        GoalieStartRow(game.game_id, TBL, VASILEVSKIY, "actual", game.start_ts),
        GoalieStartRow(game.game_id, PIT, JARRY, "actual", game.start_ts),
    ]


def test_missing_special_teams_leave_columns_empty() -> None:
    game = parse_schedule_week(fixture("schedule_2021-10-12"), SEASON, {2})[0].game
    box, pbp = parse_boxscore(fixture("boxscore_2021020001")), parse_play_by_play(fixture("pbp_2021020001"))
    stats = game_records(game, box, pbp, special={}).stats
    assert all(row.pp_opps is None and row.pk_ga is None for row in stats)


def test_starter_falls_back_to_the_first_goalie_in_net() -> None:
    payload = fixture("boxscore_2021020001")
    for side in ("homeTeam", "awayTeam"):
        for goalie in payload["playerByGameStats"][side]["goalies"]:
            goalie["starter"] = False
    starters = actual_starters(parse_boxscore(payload), parse_play_by_play(fixture("pbp_2021020001")))
    assert starters == {TBL: VASILEVSKIY, PIT: JARRY}


def test_special_teams_join_power_play_and_penalty_kill_rows() -> None:
    powerplay = [{"gameId": 1, "teamId": PIT, "ppOpportunities": 3, "powerPlayGoalsFor": 1}]
    penalty_kill = [
        {"gameId": 1, "teamId": PIT, "timesShorthanded": 2, "ppGoalsAgainst": 0},
        {"gameId": 1, "teamId": TBL, "timesShorthanded": 3, "ppGoalsAgainst": 1},
    ]
    assert parse_special_teams(powerplay, penalty_kill) == {(1, PIT): SpecialTeams(3, 1, 2, 0)}


def test_standings_give_names_and_alignment_for_the_season() -> None:
    standings = parse_standings(fixture("standings_2022-04-29"), SEASON)
    assert standings["TBL"] == ("Tampa Bay Lightning", "Atlantic", "Eastern")
    assert parse_standings(fixture("standings_2022-04-29"), 20222023) == {}


class FakeScheduleApi:
    """Serves schedule weeks from a dict; the season runs from the first to the last key."""

    def __init__(self, weeks: dict[date, dict[str, Any]]) -> None:
        self.weeks = weeks
        self.requested: list[date] = []

    def standings_window(self, season: int) -> tuple[date, date]:
        return min(self.weeks), max(self.weeks)

    def schedule_week(self, start: date) -> dict[str, Any]:
        self.requested.append(start)
        return self.weeks[start]


FIRST_WEEK, SECOND_WEEK = date(2021, 10, 12), date(2021, 10, 19)


def week_of(start: date, games: list[dict[str, Any]], next_start: date | None) -> dict[str, Any]:
    """A schedule week of a season that opens on FIRST_WEEK and ends in SECOND_WEEK."""
    return {
        "regularSeasonStartDate": FIRST_WEEK.isoformat(),
        "playoffEndDate": SECOND_WEEK.isoformat(),
        "nextStartDate": next_start.isoformat() if next_start else None,
        "gameWeek": [{"date": start.isoformat(), "games": games}],
    }


def test_season_schedule_walks_every_week_once() -> None:
    games = fixture("schedule_2021-10-12")["gameWeek"][1]["games"]
    api = FakeScheduleApi({
        FIRST_WEEK: week_of(FIRST_WEEK, games[:2], SECOND_WEEK),
        SECOND_WEEK: week_of(SECOND_WEEK, games[2:], date(2021, 10, 26)),
    })
    schedule = season_schedule(api, SEASON, {2})  # type: ignore[arg-type]
    assert [scheduled.game.game_id for scheduled in schedule] == sorted(game["id"] for game in games)
    assert api.requested == [FIRST_WEEK, SECOND_WEEK]


def test_season_schedule_rejects_conflicting_duplicates() -> None:
    games = fixture("schedule_2021-10-12")["gameWeek"][1]["games"]
    changed = json.loads(json.dumps(games[0]))
    changed["startTimeUTC"] = "2021-10-14T00:00:00Z"
    api = FakeScheduleApi({
        FIRST_WEEK: week_of(FIRST_WEEK, [games[0]], SECOND_WEEK),
        SECOND_WEEK: week_of(SECOND_WEEK, [changed], None),
    })
    with pytest.raises(IngestError, match="listed twice"):
        season_schedule(api, SEASON, {2})  # type: ignore[arg-type]
