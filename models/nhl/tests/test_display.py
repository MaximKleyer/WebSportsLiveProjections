"""What the commands print (pipelines.display): plain when piped, ASCII where only ASCII prints."""

import io
import re
import sys
from datetime import date

import pytest
from rich.console import Console, RenderableType

from core.betting import odds_api
from pipelines import display, season_run
from sports.nhl.verify import Check


def render(view: RenderableType, *, width: int = 200, terminal: bool = False, encoding: str = "utf-8") -> str:
    """What `view` prints on a console of this kind (a terminal in colour, or a pipe)."""
    stream = io.TextIOWrapper(io.BytesIO(), encoding=encoding)
    out = Console(file=stream, width=width, force_terminal=terminal, color_system="truecolor" if terminal else None,
                  legacy_windows=False, highlight=False, markup=False, emoji=False, record=True)
    out.print(view)
    return "\n".join(line.rstrip() for line in out.export_text().splitlines())


def test_the_win_bar_splits_in_the_teams_colours_on_a_colour_terminal() -> None:
    out = Console(file=io.StringIO(), width=40, force_terminal=True, color_system="truecolor", legacy_windows=False)
    segments = [segment for segment in out.render(display.WinBar(0.25)) if "━" in segment.text]
    assert [(segment.text, segment.style.color.name) for segment in segments] == [
        ("━" * 5, display.AWAY), ("━" * 15, display.HOME)]  # a quarter of BAR_WIDTH for the away team
    assert render(display.WinBar(0.25), width=40, terminal=True).strip() == f"25.0% {'━' * 20} 75.0%"


@pytest.mark.parametrize(("terminal", "encoding", "width"), [(False, "utf-8", 40), (True, "cp1252", 40), (True, "utf-8", 17)])
def test_the_win_bar_is_plain_text_off_a_terminal_in_ascii_or_without_room(terminal: bool, encoding: str, width: int) -> None:
    assert render(display.WinBar(0.574), width=width, terminal=terminal, encoding=encoding).strip() == "57.4% - 42.6%"


def test_section_lines_are_dashed_or_ascii_dots() -> None:
    table = display._table()
    table.add_column("Team")
    table.add_row("A", end_section=True)
    table.add_row("B")
    assert render(table).splitlines() == ["Team", "────", "A", "╌╌╌╌", "B"]
    assert render(table, encoding="cp1252").splitlines() == ["Team", "----", "A", "....", "B"]


def test_facts_join_with_a_dot_or_a_bar() -> None:
    facts = display.Facts("2,000 simulated seasons", "", "8 of 1,344 games played")  # an empty fact is left out
    assert render(facts).strip() == "2,000 simulated seasons · 8 of 1,344 games played"
    assert render(facts, encoding="cp1252").strip() == "2,000 simulated seasons | 8 of 1,344 games played"


def test_a_piped_console_is_wide_and_never_stops_on_a_missing_character(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("COLUMNS", raising=False)
    buffer = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(buffer, encoding="cp1252"))
    out = display.console()
    assert out.width == display.PIPED_WIDTH and out.color_system is None
    out.print("V. Vaněček 51%")  # neither "ě" nor "č" is in cp1252
    sys.stdout.flush()
    assert buffer.getvalue().decode("cp1252").strip() == "V. Van??ek 51%"


def test_checks_are_grouped_by_season_with_the_acceptance_count() -> None:
    checks = [Check(20232024, "games vs official schedule", True, "1,312/1,312", True),
              Check(20232024, "playoff bracket", False, "series 3 has 8 games", False),
              Check(20242025, "scores vs boxscores", False, "1,311/1,312 match", True)]
    lines = render(display.checks_view(checks)).splitlines()
    rows = [line.split() for line in lines if re.search(r"PASS|FAIL|WARN", line)]
    assert [row[:2] for row in rows] == [["2023-24", "PASS"], ["WARN", "playoff"], ["2024-25", "FAIL"]]
    assert lines[-1] == "Acceptance: 1 of 2 checks failed"


def team(abbrev: str, points: int, games: int = 2) -> season_run.TeamStanding:
    return season_run.TeamStanding(abbrev, f"Team {abbrev}", games, points // 2, games - points // 2, 0, points,
                                   points / (2 * games) if games else None, points // 2, points // 2, 6, 5)


def test_standings_mark_the_playoff_places() -> None:
    division = [team("AAA", 4), team("BBB", 2), team("CCC", 2), team("DDD", 0, games=0)]
    tables = season_run.StandingsTables(20242025, "2024-10-10", 4, 3, 2, [
        season_run.ConferenceStandings("Eastern", [("Atlantic", division)], division[3:])])
    lines = render(display.standings_view(tables), width=120).splitlines()
    assert lines[0] == "2024-25 standings before Thursday, October 10, 2024 (4 games played)"
    assert "EASTERN CONFERENCE" in lines
    first = lines.index("Atlantic")
    body = lines[first + 3:first + 8]
    assert [line.split()[:2] for line in body] == [["1", "AAA"], ["2", "BBB"], ["3", "CCC"], ["╌" * len(body[3])], ["4", "DDD"]]
    assert body[1].split()[4:] == ["2", "1", "1", "0", "2", ".500", "1", "1", "6", "5", "+1"]  # after "2 BBB Team BBB"
    assert body[4].split()[4:10] == ["0", "0", "0", "0", "0", "-"]  # no game yet: no points percentage
    assert any(line.split()[:2] == ["WC1", "DDD"] for line in lines)
    assert lines[-1].startswith("Lines mark the playoff places: the top 3 of each division, then 2 wild cards")


@pytest.mark.parametrize(("remaining", "style"), [(452, display.GOOD), (60, display.WARN), (2, display.BAD)])
def test_the_odds_api_usage_line(remaining: int, style: str) -> None:
    settings = odds_api.OddsApiSettings("https://example.test/v4", "icehockey_nhl", "us", ("h2h", "spreads", "totals"), 30)
    status = odds_api.quota_status(odds_api.Usage(500 - remaining, remaining, 3), settings, 1, date(2026, 10, 1), calls=1)
    line = display.odds_usage(status)
    if remaining == 452:
        assert render(line) == ("1 call this run, 3 credits · day 1 of 31 of the quota month: 48 of 500 credits used (10%),"
                                " 452 left · about 150 more odds calls at 3 credits, 4.8 a day until the reset on Nov 1")
    assert line.facts[-1].style == style  # green with a call a day left; yellow below that; red with none


def test_status_words() -> None:
    assert [str(display.status(*args)) for args in ((True,), (False, True), (False, False))] == ["PASS", "FAIL", "WARN"]
