"""`nhl daily` (Phase 8) offline on a small league: predictions, bets and the report."""

import re
import sqlite3
from contextlib import closing
from datetime import date
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from core.betting import lines as market_lines
from core.betting import odds_api
from core.config import load_config
from core.data import db
from pipelines import daily_run, display
from pipelines.cli import DEFAULT_CONFIG, app
from sports.nhl import starters
from test_display import render
from test_season_run import PLAYED_DAYS, seed_nhl_league

runner = CliRunner()


@pytest.fixture
def league(tmp_path: Path) -> tuple[Path, list[str]]:
    """The 16-team league, half played, with a config that simulates seasons quickly."""
    values = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    values["paths"]["db"] = str(tmp_path / "nhl.sqlite")
    values["paths"]["outputs"] = str(tmp_path / "outputs")
    values["season_sim"]["n_sims"] = 200
    path = tmp_path / "nhl.yaml"
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    assert runner.invoke(app, ["--config", str(path), "migrate"]).exit_code == 0
    with closing(db.connect(tmp_path / "nhl.sqlite")) as conn, db.transaction(conn):
        days = seed_nhl_league(conn)
    return path, days


def first_game(conn: sqlite3.Connection, day: str) -> sqlite3.Row:
    return conn.execute("SELECT * FROM games WHERE date = ? ORDER BY start_ts, game_id LIMIT 1", (day,)).fetchone()


def csvs(tmp_path: Path, game: sqlite3.Row) -> tuple[Path, Path]:
    """Lines (a moneyline no model would pass up; totals at 6.5 at two books and 5.5 at one) and a
    confirmed home starter, all known that morning."""
    day, game_id = game["date"], game["game_id"]
    quotes = [f"{game_id},a,ml,home,,+400,{day}T11:00:00Z,0", f"{game_id},a,ml,away,,+400,{day}T11:00:00Z,0"]
    for book, line in (("a", 6.5), ("b", 6.5), ("c", 5.5)):
        quotes += [f"{game_id},{book},total,over,{line},-110,{day}T11:00:00Z,0",
                   f"{game_id},{book},total,under,{line},-110,{day}T11:00:00Z,0"]
    lines_csv = tmp_path / "lines.csv"
    lines_csv.write_text("\n".join([",".join(market_lines.CSV_COLUMNS), *quotes]) + "\n", encoding="utf-8")
    starters_csv = tmp_path / "starters.csv"
    starters_csv.write_text(f"{','.join(starters.CSV_COLUMNS)}\n{game_id},home,777,confirmed,{day}T10:00:00Z\n",
                            encoding="utf-8")
    return lines_csv, starters_csv


def test_the_day_is_predicted_bet_and_reported(league: tuple[Path, list[str]], tmp_path: Path) -> None:
    config_file, days = league
    config = load_config(config_file)
    day = days[PLAYED_DAYS]
    now = f"{day}T12:00:00Z"
    settings = odds_api.OddsApiSettings("https://example.test/v4", "icehockey_nhl", "us", ("h2h", "spreads", "totals"), 30)
    quota = odds_api.quota_status(odds_api.Usage(48, 452, 3), settings, 1, date.fromisoformat(day), calls=1)
    with closing(db.connect(config.path("paths.db"))) as conn:
        game = first_game(conn, day)
        lines_csv, starters_csv = csvs(tmp_path, game)
        result = daily_run.run(conn, config, day, clock=lambda: now, starters_csv=starters_csv, lines_csv=lines_csv,
                               odds_quota=quota)
        rows = conn.execute("SELECT game_id, as_of, created_ts, total_line, p_over, p_home_pl FROM predictions"
                            " ORDER BY pred_id").fetchall()
        bets = conn.execute("SELECT count(*) FROM bets").fetchone()[0]

    assert result.pulled.season is None and (result.pulled.starters, result.pulled.quotes) == (1, 8)
    assert len(rows) == 8 == len(result.games)  # every game of the day, none started
    assert {(row["as_of"], row["created_ts"]) for row in rows} == {(now, now)}
    by_game = {row["game_id"]: row for row in rows}
    assert by_game[game["game_id"]]["total_line"] == 6.5  # two books to one
    assert 0 < by_game[game["game_id"]]["p_over"] < 1
    assert sum(row["total_line"] is None and row["p_over"] is None for row in rows) == 7
    first = result.games[0]
    assert first.prediction.features["home_starter"] == 777
    assert first.prediction.features["home_starter_source"] == "confirmed"
    assert first.market_home == pytest.approx(0.5) and first.books == 1
    assert bets == len(result.flags.flagged) >= 1
    assert all(flag.game_id == game["game_id"] for flag in result.flags.flagged)
    assert result.season is not None and result.season.n_sims == 200

    paths = daily_run.write(result, tmp_path / "outputs")
    printed = render(display.daily_view(result, paths))
    projected = daily_run.project(first, result)
    assert f"{projected.away_goals:.1f} - {projected.home_goals:.1f}" in printed
    assert "O 5.5" in printed and "O 6.5" in printed and "Market total" in printed
    assert "6.5: over" in printed and "777 (confirmed)" in printed
    assert re.search(r"^Bets\s*$", printed, re.MULTILINE) and re.search(r"\sml (home|away)\s+\+400\s", printed)
    assert "Odds API" in printed and "1 call this run, 3 credits" in printed and "48 of 500 credits used" in printed
    assert projected.away_goals + projected.home_goals == pytest.approx(projected.total)
    assert [line for line, _ in projected.overs] == [5.5, 6.5] and projected.overs[0][1] > projected.overs[1][1]

    report = paths[0].read_text(encoding="utf-8")
    for heading in ("# NHL daily: " + day, "## Games", "## Bets", "## Record", "## Season odds"):
        assert heading in report
    assert "The Odds API: 1 call (3 credits); 48 of 500 credits used this quota month, 452 left" in report
    assert f"{game['game_id']}" in paths[2].read_text(encoding="utf-8")  # the bets table
    table = paths[1].read_text(encoding="utf-8")
    assert table.count("\n") == 9  # a header and eight games
    columns = set(table.splitlines()[0].split(","))
    assert {"away_goals", "home_goals", "p_over_5.5", "p_over_6.5", "p_away_minus_1.5"} <= columns


def test_games_that_have_started_are_not_predicted(league: tuple[Path, list[str]], tmp_path: Path) -> None:
    config_file, days = league
    config = load_config(config_file)
    day = days[PLAYED_DAYS]
    with closing(db.connect(config.path("paths.db"))) as conn:
        result = daily_run.run(conn, config, day, clock=lambda: f"{day}T23:30:00Z", season_odds=False)
        assert conn.execute("SELECT count(*) FROM predictions").fetchone()[0] == 0
    assert len(result.games) == 8 and all(game.prediction is None for game in result.games)
    assert "No game left to predict" in daily_run.report_markdown(result)
    printed = render(display.daily_view(result, daily_run.write(result, tmp_path / "outputs")))
    assert "No game left to predict" in printed and "Started before the run, so not predicted: " in printed


def test_the_default_day_is_the_next_to_have_a_game(league: tuple[Path, list[str]]) -> None:
    config_file, days = league
    with closing(db.connect(load_config(config_file).path("paths.db"))) as conn:
        assert daily_run.next_game_day(conn, f"{days[3]}T23:30:00Z") == days[4]
        assert daily_run.next_game_day(conn, f"{days[3]}T12:00:00Z") == days[3]
        with pytest.raises(ValueError, match="no game starts after"):
            daily_run.next_game_day(conn, "2099-01-01T00:00:00Z")


def test_nhl_daily_offline(league: tuple[Path, list[str]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config_file, days = league
    day = days[PLAYED_DAYS + 1]
    monkeypatch.setattr(db, "now_ts", lambda: f"{day}T12:00:00Z")  # the morning of the day, not the real clock
    with closing(db.connect(load_config(config_file).path("paths.db"))) as conn:
        lines_csv, starters_csv = csvs(tmp_path, first_game(conn, day))
    result = runner.invoke(app, ["--config", str(config_file), "daily", "--offline", "--date", day,
                                 "--lines", str(lines_csv), "--starters", str(starters_csv)])
    assert result.exit_code == 0, result.output
    assert "8 of 8 games predicted at 12:00 UTC" in result.output and re.search(r"^Bets\s*$", result.output, re.MULTILINE)
    assert "Score" in result.output and "O 6.5" in result.output and "Starting goalies" in result.output
    assert (tmp_path / "outputs" / "daily" / f"{day}.md").exists()
    assert (tmp_path / "outputs" / "daily" / f"{day}_predictions.csv").exists()


def test_starters_import_command(league: tuple[Path, list[str]], tmp_path: Path) -> None:
    config_file, days = league
    with closing(db.connect(load_config(config_file).path("paths.db"))) as conn:
        _, starters_csv = csvs(tmp_path, first_game(conn, days[PLAYED_DAYS]))
    result = runner.invoke(app, ["--config", str(config_file), "starters", "import", str(starters_csv)])
    assert result.exit_code == 0 and "1 starter announcements imported" in result.output
    bad = tmp_path / "bad.csv"
    bad.write_text(f"{','.join(starters.CSV_COLUMNS)}\n1,home,77,rumoured,2024-10-08T18:00:00Z\n", encoding="utf-8")
    result = runner.invoke(app, ["--config", str(config_file), "starters", "import", str(bad)])
    assert result.exit_code == 1 and "status" in result.output


class StandInApi:
    """The NHL API as the daily run uses it once ingest is stubbed: seasons and game pages."""

    def __init__(self, pages: dict[int, dict]) -> None:
        self.pages = pages

    def seasons(self) -> list[int]:
        return [20242025]

    def landing(self, game_id: int) -> dict:
        return self.pages[game_id]


def page(game: sqlite3.Row, home_goalies: list[int], away_goalies: list[int]) -> dict:
    def listed(goalies: list[int]) -> dict:
        return {"leaders": [{"playerId": goalie, "name": {"default": f"G. {goalie}"}} for goalie in goalies]}

    return {"homeTeam": {"id": game["home_id"]}, "awayTeam": {"id": game["away_id"]},
            "matchup": {"goalieComparison": {"homeTeam": listed(home_goalies), "awayTeam": listed(away_goalies)}}}


def test_online_the_day_s_goalie_lists_are_stored_before_predicting(
    league: tuple[Path, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    config_file, days = league
    config = load_config(config_file)
    day = days[PLAYED_DAYS]
    monkeypatch.setattr(daily_run.nhl_ingest, "ingest_season", lambda *args, **kwargs: None)
    ticks = iter(range(100))
    with closing(db.connect(config.path("paths.db"))) as conn:
        games = conn.execute("SELECT * FROM games WHERE date = ? ORDER BY start_ts, game_id", (day,)).fetchall()
        pages = {game["game_id"]: page(game, [500 + game["home_id"]], [500 + game["away_id"]]) for game in games}
        result = daily_run.run(conn, config, day, clock=lambda: f"{day}T12:00:{next(ticks):02d}Z",
                               api=StandInApi(pages), season_odds=False)  # type: ignore[arg-type]
        stored = conn.execute("SELECT count(*), max(snapshot_ts) FROM goalie_rosters").fetchone()
    teams = {team for game in games for team in (game["home_id"], game["away_id"])}  # some play twice a day here
    assert result.pulled.season == 20242025 and result.pulled.rosters == len(teams)
    assert stored[0] == 2 * len(games) and stored[1] < result.now  # every list is known to the predictions
    assert result.goalie_names[500 + games[0]["home_id"]] == f"G. {500 + games[0]['home_id']}"
    assert all(game.prediction is not None for game in result.games)


def odds_event(game: sqlite3.Row) -> dict:
    """Live odds on `game` in The Odds API's v4 format (as in test_odds_api), quoted that morning."""
    home, away, quoted = f"Team {game['home_id']}", f"Team {game['away_id']}", f"{game['date']}T11:00:00Z"
    return {"id": f"event-{game['game_id']}", "sport_key": "icehockey_nhl", "commence_time": game["start_ts"],
            "home_team": home, "away_team": away, "bookmakers": [{
                "key": "draftkings", "title": "DraftKings", "last_update": quoted, "markets": [
                    {"key": "h2h", "last_update": quoted,
                     "outcomes": [{"name": home, "price": -135}, {"name": away, "price": 114}]},
                    {"key": "totals", "last_update": quoted,
                     "outcomes": [{"name": "Over", "price": -108, "point": 6.0},
                                  {"name": "Under", "price": -112, "point": 6.0}]},
                ]}]}


def test_online_with_live_odds_the_predictions_follow_the_goalie_lists(
    league: tuple[Path, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Goalie lists and live odds in one run: the odds' matching once took the place of the time of
    the last list fetched, and the run crashed reading it as a timestamp."""
    config_file, days = league
    config = load_config(config_file)
    day = days[PLAYED_DAYS]
    monkeypatch.setattr(daily_run.nhl_ingest, "ingest_season", lambda *args, **kwargs: None)
    ticks = iter(range(100))
    with closing(db.connect(config.path("paths.db"))) as conn:
        games = conn.execute("SELECT * FROM games WHERE date = ? ORDER BY start_ts, game_id", (day,)).fetchall()
        pages = {game["game_id"]: page(game, [500 + game["home_id"]], [500 + game["away_id"]]) for game in games}
        result = daily_run.run(conn, config, day, clock=lambda: f"{day}T12:00:{next(ticks):02d}Z",
                               api=StandInApi(pages), odds_events=[odds_event(games[0])],  # type: ignore[arg-type]
                               season_odds=False)
        last_list = conn.execute("SELECT max(snapshot_ts) FROM goalie_rosters").fetchone()[0]
    assert result.pulled.quotes == 4  # both moneyline sides, over and under
    assert last_list < result.now  # every list is known to the predictions
    first = result.games[0]
    assert first.market_home is not None and first.total_line == 6.0
    assert all(game.prediction is not None for game in result.games)
