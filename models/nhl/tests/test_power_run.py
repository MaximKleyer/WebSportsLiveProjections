"""`nhl power`: the model's team ratings with context ratings, each scored 0-100."""

import re
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from core.config import load_config
from core.data import db
from core.data.snapshots import Snapshot
from pipelines import power_run
from pipelines.cli import DEFAULT_CONFIG, app
from sports.nhl.adapter import NhlAdapter
from test_season_run import PLAYED_DAYS, SEASON, seed_nhl_league

runner = CliRunner()


def config_for(tmp_path: Path) -> Path:
    values = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    values["paths"]["db"] = str(tmp_path / "nhl.sqlite")
    values["paths"]["outputs"] = str(tmp_path / "outputs")
    path = tmp_path / "nhl.yaml"
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    assert runner.invoke(app, ["--config", str(path), "migrate"]).exit_code == 0
    return path


@pytest.fixture
def two_seasons(tmp_path: Path) -> tuple[Path, list[str]]:
    """The 16-team league: 2023-24 complete, 2024-25 half played. Low team ids are stronger."""
    path = config_for(tmp_path)
    with closing(db.connect(tmp_path / "nhl.sqlite")) as conn, db.transaction(conn):
        seed_nhl_league(conn, played_days=30, season=20232024)
        days = seed_nhl_league(conn)
    return path, days


def test_scores_are_percentiles_of_the_reference() -> None:
    reference = pd.Series(np.random.default_rng(1).normal(size=20_000))
    scored = power_run.score(pd.Series([0.0, 1.0, np.nan]), reference)
    assert scored[0] == pytest.approx(50, abs=1) and scored[1] == pytest.approx(84.1, abs=1) and np.isnan(scored[2])
    assert power_run.score(pd.Series([1.0]), reference, higher_is_better=False)[0] == pytest.approx(15.9, abs=1)
    assert power_run.score(pd.Series([1.0]), pd.Series([2.0, 2.0])).isna().all()  # no spread to score against


def test_a_stat_that_repeats_counts_few_prior_games_and_noise_counts_many() -> None:
    rng = np.random.default_rng(3)
    rows = []
    for team in range(40):
        level = rng.uniform(0.35, 0.65)  # each team's true 5v5 share; every power play is a 20% coin
        for game in range(60):
            xg = rng.gamma(20, 0.12, size=2)
            rows.append({"season": 1, "team_id": team, "game_id": team * 100 + game, "start_ts": f"{game:03d}",
                         "xg_5v5": 2 * level * xg[0], "xga_5v5": 2 * (1 - level) * xg[1],
                         "pp_opps": 3, "pp_goals": rng.binomial(3, 0.2), "pk_opps": 3, "pk_ga": rng.binomial(3, 0.2)})
    priors = power_run.prior_games(pd.DataFrame(rows))
    assert priors["five_share"] < 5 < 50 < priors["pp_pct"]


def test_context_ratings_count_their_prior_games_first() -> None:
    league = {"pp_pct": 0.2, "pk_pct": 0.8, "opportunities": 3.0, "xg": 2.0}
    priors = {"five_share": 5.0, "pp_pct": 10.0, "pk_pct": 20.0, "shorthanded": 30.0}
    team = pd.DataFrame({"games": [10.0], "pp_goals": [3.0], "pp_opps": [10.0], "pk_ga": [1.0], "pk_opps": [20.0],
                         "xgf": [30.0], "xga": [10.0]})
    values = power_run._values(team, league, priors).iloc[0]
    assert values["pp_pct"] == pytest.approx((3 + 30 * 0.2) / (10 + 30))  # 10 games of 3 power plays at 20%
    assert values["pk_pct"] == pytest.approx(1 - (1 + 60 * 0.2) / (20 + 60))
    assert values["shorthanded"] == pytest.approx((20 + 90) / (10 + 30))
    assert values["five_share"] == pytest.approx((30 + 10) / (40 + 20))


def test_the_model_s_parts_add_up_to_its_overall_view(two_seasons: tuple[Path, list[str]]) -> None:
    config_file, days = two_seasons
    config = load_config(config_file)
    with closing(db.connect(config.path("paths.db"))) as conn:
        strengths = NhlAdapter(conn, config).team_strengths(SEASON, Snapshot.before_day(conn, days[PLAYED_DAYS], 60))
    assert len(strengths) == 16
    assert strengths["net"].to_numpy() == pytest.approx((strengths["offense"] + strengths["defense"]
                                                         + strengths["goalies"]).to_numpy())
    assert strengths["p_win"].between(0, 1).all()
    assert strengths.sort_values("net")["p_win"].is_monotonic_increasing  # a better team beats an average one more
    by_team = strengths.set_index("team_id")
    assert by_team.loc[1, "net"] > 0 > by_team.loc[16, "net"]


def test_power_rankings_score_every_team(two_seasons: tuple[Path, list[str]], tmp_path: Path) -> None:
    config_file, days = two_seasons
    config = load_config(config_file)
    day = days[PLAYED_DAYS]
    with closing(db.connect(config.path("paths.db"))) as conn:
        result = power_run.run(conn, config, day)
    table = result.table
    assert result.reference == (20232024,) and result.played == 128
    assert list(table["rank"]) == list(range(1, 17)) and table["net"].is_monotonic_decreasing
    assert table["overall_score"].is_monotonic_decreasing and table["team_id"].iloc[0] <= 4
    for name in ("overall", "offense", "defense"):
        assert table[f"{name}_score"].between(0, 100).all(), name
    # The seeded league records no goalies, 5v5 xG or special teams: nothing to tell its teams apart by.
    for name in ("goalies", "five", "pp", "pk", "discipline"):
        assert table[f"{name}_score"].isna().all(), name
    assert table["trend"].notna().all()
    paths = power_run.write(result, tmp_path / "outputs")
    assert paths[0].read_text(encoding="utf-8").startswith("# Power rankings: 2024-25 before")
    assert len(paths[1].read_text(encoding="utf-8").splitlines()) == 17

    printed = runner.invoke(app, ["--config", str(config_file), "power", "--date", day])
    assert printed.exit_code == 0, printed.output
    assert "2024-25 power rankings before" in printed.output and "Behind the numbers" in printed.output
    assert re.search(r"^ 1\s+T0\d\s+Team \d\s+\d+\s+\d+\.\d%\s+\d+\s+\d+\s+-\s+-", printed.output, re.MULTILINE)


def test_power_rankings_need_an_earlier_complete_season(tmp_path: Path) -> None:
    config_file = config_for(tmp_path)
    with closing(db.connect(tmp_path / "nhl.sqlite")) as conn, db.transaction(conn):
        days = seed_nhl_league(conn)
    result = runner.invoke(app, ["--config", str(config_file), "power", "--date", days[PLAYED_DAYS]])
    assert result.exit_code == 1 and "no complete season before 2024-25" in result.output
