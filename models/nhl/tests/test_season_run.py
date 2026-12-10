"""`nhl simulate` and `nhl standings` on a small league in the NHL's format, and the NHL.com check."""

import itertools
import re
import sqlite3
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from core.config import load_config
from core.data import db
from core.data.snapshots import Snapshot
from core.data.store import GameRow, ShotRow, TeamGameStatsRow, TeamRow, upsert
from core.season.standings import rank
from pipelines import season_run
from pipelines.cli import DEFAULT_CONFIG, app
from sports.nhl import standings_check
from sports.nhl.adapter import NhlAdapter
from sports.nhl.tiebreakers import PRESIDENTS_TROPHY

runner = CliRunner()
SEASON = 20242025
ALIGNMENT = {"Atlantic": "Eastern", "Metropolitan": "Eastern", "Central": "Western", "Pacific": "Western"}
TEAMS = {team: division for team, division in zip(range(1, 17), [d for d in ALIGNMENT for _ in range(4)])}
FIRST_DAY = date(2024, 10, 8)
PLAYED_DAYS = 16  # of 30 game days, eight games each


def seed_nhl_league(conn: sqlite3.Connection, played_days: int = PLAYED_DAYS, season: int = SEASON) -> list[str]:
    """Sixteen teams in two conferences of two divisions; each pair meets twice. Returns the game days."""
    upsert(conn, [TeamRow(team, f"T{team:02d}", f"Team {team}", division, ALIGNMENT[division])
                  for team, division in TEAMS.items()])
    rng = np.random.default_rng(season)
    first_day = FIRST_DAY.replace(year=season // 10000)
    pairs = list(itertools.permutations(TEAMS, 2))
    rng.shuffle(pairs)
    games, stats, shots, days = [], [], [], []
    for index, (home, away) in enumerate(pairs):
        day = (first_day + timedelta(days=index // 8)).isoformat()
        if not days or days[-1] != day:
            days.append(day)
        game_id = (season // 10000) * 1_000_000 + 20_000 + index + 1
        played = index // 8 < played_days
        if not played:
            games.append(GameRow(game_id, season, 2, day, f"{day}T23:00:00Z", home, away, None, None, None))
            continue
        strength = (17 - home) / 16 - (17 - away) / 16  # low team ids are stronger
        goals = [int(rng.poisson(3.0 * np.exp(0.3 * strength + 0.05))), int(rng.poisson(3.0 * np.exp(-0.3 * strength)))]
        final, end = list(goals), "REG"
        if goals[0] == goals[1]:
            end = "OT" if rng.uniform() < 0.6 else "SO"
            final[int(rng.uniform() < 0.45)] += 1
        games.append(GameRow(game_id, season, 2, day, f"{day}T23:00:00Z", home, away, *final, end))
        for side, (team, opponent) in enumerate(((home, away), (away, home))):
            stats.append(TeamGameStatsRow(game_id, team, goals[side], 25, None, None, None, None))
            shots += [ShotRow(game_id, 100 * side + k, team, None, None, 1 + k % 3, 600, "goal", 80.0, 0.0, "wrist",
                              5, 5, 0, None, None, None, None) for k in range(goals[side])]
    upsert(conn, games)
    upsert(conn, stats)
    upsert(conn, shots)
    return days


@pytest.fixture
def seeded(tmp_path: Path) -> tuple[Path, list[str]]:
    values = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    values["paths"]["db"] = str(tmp_path / "nhl.sqlite")
    values["paths"]["outputs"] = str(tmp_path / "outputs")
    path = tmp_path / "nhl.yaml"
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    assert runner.invoke(app, ["--config", str(path), "migrate"]).exit_code == 0
    with closing(db.connect(tmp_path / "nhl.sqlite")) as conn, db.transaction(conn):
        days = seed_nhl_league(conn)
    return path, days


def test_simulate_writes_the_odds(seeded: tuple[Path, list[str]], tmp_path: Path) -> None:
    config_file, days = seeded
    result = runner.invoke(app, ["--config", str(config_file), "simulate", "--date", days[PLAYED_DAYS], "--sims", "200"])
    assert result.exit_code == 0, result.output
    assert "2024-25 season odds from" in result.output and "200 simulated seasons" in result.output
    assert "128 of 240 games played" in result.output and "rating spread x1.00" in result.output
    assert "Eastern Conference" in result.output and "Proj. record" in result.output
    # The leader's row: GP, record and points now, then its projected record over all 30 games.
    leader = re.search(r"^ 1\s+T\d\d\s+Team \d+\s+\d+\s+\d+-\d+-\d+\s+\d+\s+(\d+)-(\d+)-(\d+)\s+\d+\.\d\s",
                       result.output, re.MULTILINE)
    assert leader and sum(int(games) for games in leader.groups()) == 30
    report = (tmp_path / "outputs" / "season_sim.md").read_text(encoding="utf-8")
    assert report.startswith("# Season simulation: 2024-25")
    assert "### Metropolitan" in report and "| T05 |" in report and "| Projected W-L-OTL |" in report
    table = (tmp_path / "outputs" / "season_sim.csv").read_text(encoding="utf-8").splitlines()
    assert len(table) == 17 and table[0].startswith("abbrev,name,team_id")


@pytest.mark.parametrize(("means", "record"), [
    ((46.6, 28.7, 8.7), "47-28-9"),
    ((46.6, 28.6, 8.8), "47-28-9"),  # each rounded alone: 47-29-9, 85 games
    ((40.4, 32.2, 9.4), "40-33-9"),  # each rounded alone: 40-32-9, 81 games
])
def test_a_projected_record_adds_up_to_the_season(means: tuple[float, float, float], record: str) -> None:
    assert season_run.projected_record(*means) == record


def test_simulate_rejects_a_bad_date(seeded: tuple[Path, list[str]]) -> None:
    config_file, _ = seeded
    result = runner.invoke(app, ["--config", str(config_file), "simulate", "--date", "2024-13-40"])
    assert result.exit_code != 0 and "YYYY-MM-DD" in result.output


def test_standings_prints_divisions_and_the_wild_card_race(seeded: tuple[Path, list[str]]) -> None:
    config_file, days = seeded
    result = runner.invoke(app, ["--config", str(config_file), "standings", "--date", days[PLAYED_DAYS]])
    assert result.exit_code == 0, result.output
    assert "2024-25 standings before" in result.output and "(128 games played)" in result.output
    assert "WESTERN CONFERENCE" in result.output and "Pacific" in result.output and "Wild card" in result.output
    assert re.search(r"^WC1\s+T\d\d\s", result.output, re.MULTILINE)


def test_a_fixed_uncertainty_scale_needs_no_fit(seeded: tuple[Path, list[str]]) -> None:
    config_file, days = seeded
    config = load_config(config_file).override({"season_sim.uncertainty_scale": 0.5})
    with closing(db.connect(load_config(config_file).path("paths.db"))) as conn:
        result = season_run.run(conn, config, days[PLAYED_DAYS], n_sims=50)
    assert (result.scale.value, result.scale.checks) == (0.5, 0)
    assert result.simulation.uncertainty_scale == 0.5
    with pytest.raises(ValueError, match="uncertainty_scale"):
        with closing(db.connect(config.path("paths.db"))) as conn:
            season_run.uncertainty_scale(conn, config.override({"season_sim.uncertainty_scale": "wide"}),
                                         NhlAdapter(conn, config), SEASON)


# --- The NHL.com check ------------------------------------------------------------------------------


def official_payload(conn: sqlite3.Connection, config_file: Path) -> tuple[dict, object]:
    """NHL.com-style final standings made from our own: the check must pass them."""
    config = load_config(config_file)
    adapter = NhlAdapter(conn, config)
    standings = adapter.standings(SEASON, Snapshot.before_day(conn, "2025-06-01", 60))
    rules = adapter.standings_rules()
    league, record = standings.league, standings.record
    order = {}
    for conference in set(league.conference):
        for position, team in enumerate(rank(league.members(conference=conference), standings, rules), start=1):
            order[team, "conferenceSequence"] = position
        for division in {league.division[t] for t in league.members(conference=conference)}:
            ranked = rank(league.members(conference=conference, division=division), standings, rules)
            for position, team in enumerate(ranked, start=1):
                order[team, "divisionSequence"] = position
        rest = [t for t in league.members(conference=conference) if order[t, "divisionSequence"] > 3]
        for position, team in enumerate(rank(rest, standings, rules), start=1):
            order[team, "wildcardSequence"] = position
    for position, team in enumerate(rank(league.members(), standings, rules), start=1):
        order[team, "leagueSequence"] = position
    rows = []
    for team, team_id in enumerate(league.teams):
        rows.append({
            "seasonId": SEASON, "teamAbbrev": {"default": f"T{team_id:02d}"},
            "conferenceName": league.conference[team], "divisionName": league.division[team],
            "gamesPlayed": int(record.games_played[team]), "wins": int(record.wins[team]),
            "losses": int(record.losses[team]), "otLosses": int(record.ot_losses[team]),
            "points": int(record.points[team]), "regulationWins": int(record.regulation_wins[team]),
            "regulationPlusOtWins": int(record.regulation_ot_wins[team]), "goalFor": int(record.goals_for[team]),
            "goalAgainst": int(record.goals_against[team]), "wildcardSequence": order.get((team, "wildcardSequence"), 0),
            "divisionSequence": order[team, "divisionSequence"], "conferenceSequence": order[team, "conferenceSequence"],
            "leagueSequence": order[team, "leagueSequence"], "clinchIndicator": "x",  # 16 teams: all qualify
        })
    return {"standings": rows}, standings


def first_round(standings: object, spec: object, rules: object) -> list[standings_check.PlayoffGame]:
    """A 4-0 sweep by the club with home ice in every first-round series, hosting games 1 and 2."""
    seeding = spec.seed(standings, rules, None)
    games = []
    for series, (first, second) in enumerate(zip(seeding.bracket[0::2], seeding.bracket[1::2]), start=1):
        for number in range(1, 5):
            home, away = (first, second) if number in (1, 2) else (second, first)
            games.append(standings_check.PlayoffGame(2024030100 + 10 * series + number, home, away, home == first))
    return games


def test_the_check_passes_the_standings_they_were_built_from(seeded: tuple[Path, list[str]]) -> None:
    config_file, _ = seeded
    with closing(db.connect(load_config(config_file).path("paths.db"))) as conn:
        conn.execute("UPDATE games SET home_score = 3, away_score = 1, end_type = 'REG' WHERE home_score IS NULL")
        official, standings = official_payload(conn, config_file)
        adapter = NhlAdapter(conn, load_config(config_file))
    rules, spec = adapter.standings_rules(), adapter.playoff_format()
    abbrevs = [f"T{team:02d}" for team in standings.league.teams]
    games = first_round(standings, spec, rules)
    checks = standings_check.check_season(SEASON, standings, rules, spec, abbrevs, official, games)
    assert [check.name for check in checks if not check.passed] == []
    assert {check.name for check in checks} >= {"records vs NHL.com", "wild-card order vs NHL.com", "playoff home ice"}


def test_the_check_catches_a_wrong_record_order_or_host(seeded: tuple[Path, list[str]]) -> None:
    config_file, _ = seeded
    with closing(db.connect(load_config(config_file).path("paths.db"))) as conn:
        conn.execute("UPDATE games SET home_score = 3, away_score = 1, end_type = 'REG' WHERE home_score IS NULL")
        official, standings = official_payload(conn, config_file)
        adapter = NhlAdapter(conn, load_config(config_file))
    rules, spec = adapter.standings_rules(), adapter.playoff_format()
    abbrevs = [f"T{team:02d}" for team in standings.league.teams]
    official["standings"][0]["points"] += 1
    first, second = official["standings"][:2]
    first["leagueSequence"], second["leagueSequence"] = second["leagueSequence"], first["leagueSequence"]
    games = first_round(standings, spec, rules)
    games[0] = standings_check.PlayoffGame(games[0].game_id, games[0].away, games[0].home, not games[0].home_won)
    failed = {c.name for c in standings_check.check_season(SEASON, standings, rules, spec, abbrevs, official, games)
              if not c.passed}
    assert failed == {"records vs NHL.com", "league order vs NHL.com", "playoff home ice", "games hosted by home ice"}


def test_a_finished_season_simulated_from_its_end_repeats_itself(seeded: tuple[Path, list[str]]) -> None:
    """The acceptance criterion end to end: fed a finished season's results, every simulated
    season has its standings, and the bracket seeded from them."""
    config_file, _ = seeded
    config = load_config(config_file)
    with closing(db.connect(config.path("paths.db"))) as conn:
        conn.execute("UPDATE games SET home_score = 2, away_score = 4, end_type = 'REG' WHERE home_score IS NULL")
        actual = NhlAdapter(conn, config).standings(SEASON, Snapshot.before_day(conn, "2025-06-01", 60))
        result = season_run.run(conn, config, "2025-06-01", season=SEASON, n_sims=30)
    assert (result.simulation.final.points == actual.record.points).all()
    assert (result.simulation.series_won >= 0).all()  # sixteen clubs, sixteen playoff spots
    best = int(np.argmax(result.table[PRESIDENTS_TROPHY].to_numpy()))
    assert result.table[PRESIDENTS_TROPHY].iloc[best] == 1.0


def test_the_backtest_scores_every_complete_season(tmp_path: Path) -> None:
    values = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    values["paths"]["db"] = str(tmp_path / "nhl.sqlite")
    values["paths"]["outputs"] = str(tmp_path / "outputs")
    values["backtest"]["burn_in_seasons"] = 0  # so the second season's scale is fit on the first
    values["season_sim"]["scale_sims"] = 100
    config_file = tmp_path / "nhl.yaml"
    config_file.write_text(yaml.safe_dump(values), encoding="utf-8")
    assert runner.invoke(app, ["--config", str(config_file), "migrate"]).exit_code == 0
    with closing(db.connect(tmp_path / "nhl.sqlite")) as conn, db.transaction(conn):
        for season in (20232024, SEASON):
            seed_nhl_league(conn, played_days=30, season=season)  # every game played
    result = runner.invoke(app, ["--config", str(config_file), "simulate", "--backtest", "--sims", "40"])
    assert result.exit_code == 0, result.output
    assert re.search(r"^2023-24\s+1\.00\s+nothing earlier to fit on", result.output, re.MULTILINE)
    assert re.search(r"^2024-25\s+\d+\.\d\d\s+4 moments of earlier seasons", result.output, re.MULTILINE)
    for variant in ("fixed", "posterior", "fitted"):
        assert re.search(rf"^{variant}\s+\d+\.\d%\s+\d+\.\d\d\s+\d\.\d{{4}}\s+\d\.\d{{4}}", result.output, re.MULTILINE)
    report = (tmp_path / "outputs" / "season_sim_backtest.md").read_text(encoding="utf-8")
    assert report.startswith("# Season simulation backtest")
    assert "## The seasons with a scale fit on earlier ones" in report and "| pooled | fitted |" in report
