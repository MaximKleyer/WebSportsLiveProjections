"""Phase 1 verification logic, on a seeded database and trimmed real API responses."""

import json
import sqlite3
from pathlib import Path
from typing import Any

from core.data.store import upsert
from sports.nhl.ingest import SpecialTeams, game_records, parse_boxscore, parse_play_by_play, parse_schedule_week
from sports.nhl.verify import bracket_problems, verify_season

FIXTURES = Path(__file__).parent / "fixtures" / "nhl"
SEASON, GAME_ID, PIT, TBL = 20212022, 2021020001, 5, 14


def fixture(name: str) -> Any:
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def series(a: int, b: int, a_wins: int, b_wins: int) -> list[tuple[int, int, int, int]]:
    return [(a, b, 3, 1)] * a_wins + [(a, b, 1, 3)] * b_wins


def test_complete_bracket_has_no_problems() -> None:
    games = series(1, 2, 4, 2) + series(3, 4, 3, 4) + series(1, 4, 4, 0)
    assert bracket_problems(games, best_of=7, complete=True) == []


def test_undecided_series_is_a_problem_only_once_the_season_is_over() -> None:
    games = series(1, 2, 3, 2)
    assert bracket_problems(games, best_of=7, complete=False) == []
    assert bracket_problems(games, best_of=7, complete=True)


def test_series_cannot_outlast_best_of() -> None:
    assert bracket_problems(series(1, 2, 5, 0), best_of=7, complete=False)


def test_missing_final_is_not_one_bracket() -> None:
    games = series(1, 2, 4, 0) + series(3, 4, 4, 0)
    assert any("not one bracket" in problem for problem in bracket_problems(games, best_of=7, complete=True))


class FakeApi:
    """Official list, boxscore and play-by-play for the 2021-22 opener."""

    def __init__(self, official_home_score: int = 2) -> None:
        self.official_home_score = official_home_score

    def official_games(self, season: int, settled: bool) -> list[dict[str, Any]]:
        return [{
            "id": GAME_ID, "gameType": 2, "gameStateId": 7, "gameScheduleStateId": 1,
            "homeTeamId": TBL, "visitingTeamId": PIT, "homeScore": self.official_home_score, "visitingScore": 6,
        }]

    def boxscore(self, game_id: int) -> dict[str, Any]:
        return fixture("boxscore_2021020001")

    def play_by_play(self, game_id: int) -> dict[str, Any]:
        return fixture("pbp_2021020001")


def seed_opener(conn: sqlite3.Connection) -> None:
    scheduled = parse_schedule_week(fixture("schedule_2021-10-12"), SEASON, {2})[0]
    upsert(conn, [scheduled.home, scheduled.away])
    upsert(conn, [scheduled.game])
    box, pbp = parse_boxscore(fixture("boxscore_2021020001")), parse_play_by_play(fixture("pbp_2021020001"))
    special = {(GAME_ID, TBL): SpecialTeams(2, 0, 3, 1), (GAME_ID, PIT): SpecialTeams(3, 1, 2, 0)}
    records = game_records(scheduled.game, box, pbp, special)
    upsert(conn, records.stats)
    upsert(conn, records.goalies)
    upsert(conn, records.starts)


def failed_checks(conn: sqlite3.Connection, api: FakeApi) -> set[str]:
    checks = verify_season(conn, api, SEASON, game_types={2}, settled=True, series_best_of=7)  # type: ignore[arg-type]
    return {check.name for check in checks if not check.passed}


def test_consistent_data_passes_every_check(conn: sqlite3.Connection) -> None:
    seed_opener(conn)
    assert failed_checks(conn, FakeApi()) == set()


def test_wrong_score_fails_both_score_checks(conn: sqlite3.Connection) -> None:
    seed_opener(conn)
    conn.execute("UPDATE games SET home_score = 3 WHERE game_id = ?", (GAME_ID,))
    assert {"scores vs boxscores", "teams and scores vs official list"} <= failed_checks(conn, FakeApi())


def test_official_list_disagreement_is_caught(conn: sqlite3.Connection) -> None:
    seed_opener(conn)
    assert failed_checks(conn, FakeApi(official_home_score=4)) == {"teams and scores vs official list"}


def test_missing_game_fails_the_id_check(conn: sqlite3.Connection) -> None:
    assert "regular-season game ids" in failed_checks(conn, FakeApi())


def test_goalie_goals_that_do_not_add_up_are_flagged(conn: sqlite3.Connection) -> None:
    seed_opener(conn)
    conn.execute("UPDATE goalie_games SET goals_against = 6 WHERE team_id = ?", (TBL,))  # as if no empty-netters
    assert failed_checks(conn, FakeApi()) == {"goalie GA + empty-net goals"}
