"""core.season.simulate: sampling, series odds, and whole seasons on a small made-up league."""

import itertools
import math

import numpy as np
import pytest

from core.eval.calibration import PlattScaling
from core.game_model import derived
from core.ratings.poisson_ratings import Ratings, RatingsPosterior
from core.season import simulate as sim
from core.season.standings import UNPLAYED, League, Schedule, Standings
from sports.nhl import tiebreakers
from sports.nhl.game_model import GameParams, score_distribution

PARAMS = GameParams(0.02, 0.4, (0.45, 0.6, 0.3), 0.0, 0.4, 0.62, 0.52)
RULES = tiebreakers.standings_rules(2, 1)
FORMAT = tiebreakers.playoff_format(3, 2, 7, (1, 2, 5, 7), 2)


def distribution(lam_home: float, lam_away: float, playoff: bool):  # noqa: ANN201 - a GameModel.distribution
    return score_distribution(lam_home, lam_away, PARAMS, playoff=playoff, max_goals=10, empty_net_leads=(1, 2, 3),
                              calibration=PlattScaling(0.02, 1.05))


MODEL = sim.GameModel(distribution, p_shootout=1 - PARAMS.ot_decided, p_home_shootout=PARAMS.shootout_home)

# --- Sampling -----------------------------------------------------------------------------------


def test_alias_draws_follow_their_rows() -> None:
    probabilities = np.array([[0.5, 0.3, 0.2, 0.0], [0.1, 0.1, 0.1, 0.7]])
    table = sim.AliasTable(probabilities)
    rng = np.random.default_rng(0)
    for row in (0, 1):
        draws = table.sample(np.full(200_000, row), rng.random(200_000))
        assert np.bincount(draws, minlength=4) / 200_000 == pytest.approx(probabilities[row], abs=0.004)


def test_grid_sampling_follows_the_game_model() -> None:
    """A game between grid points plays at one of the four around it: on average, the bilinear mix."""
    box = sim._Box()
    box.cover(np.array([0.9, 1.3]), np.array([0.8, 1.2]))
    grid = sim.ResultGrid(MODEL, box, step=0.04)
    x, y = 1.1123, 0.9871
    exact = derived.result_probabilities(distribution(math.exp(x), math.exp(y), False), MODEL.p_shootout,
                                         MODEL.p_home_shootout)
    rng = np.random.default_rng(1)
    n = 400_000
    chosen = grid.sample(np.full(n, x), np.full(n, y), rng.random((n, 3)))
    layout = grid.layout
    home_won = layout.home_won[chosen].mean()
    assert home_won == pytest.approx(exact[layout.home_won].sum(), abs=0.003)
    assert (layout.end[chosen] == derived.SHOOTOUT).mean() == pytest.approx(exact[layout.end == derived.SHOOTOUT].sum(),
                                                                           abs=0.002)
    assert (layout.home[chosen] + layout.away[chosen]).mean() == pytest.approx(
        exact @ (layout.home + layout.away), abs=0.01)


def test_win_grid_is_within_a_hundredth_of_a_point_of_the_model() -> None:
    box = sim._Box()
    box.cover(np.array([0.7, 1.5]), np.array([0.7, 1.5]))
    grid = sim.WinGrid(MODEL, box, step=0.04)
    rng = np.random.default_rng(2)
    x, y = rng.uniform(0.75, 1.45, 60), rng.uniform(0.75, 1.45, 60)
    exact = [derived.p_home_win(distribution(math.exp(a), math.exp(b), True)) for a, b in zip(x, y)]
    assert grid.probability(x, y) == pytest.approx(exact, abs=2e-4)


# --- Series -------------------------------------------------------------------------------------


def brute_force(p_host: float, p_visit: float, hosted: set[int], score: tuple[int, int] = (0, 0)) -> float:
    """P(the host wins): every way the remaining games could go, as if all seven were always played."""
    played = sum(score)
    total = 0.0
    for outcomes in itertools.product((True, False), repeat=7 - played):
        p, won, lost, host_won = 1.0, score[0], score[1], None
        for game, host_wins in enumerate(outcomes, start=played + 1):
            chance = p_host if game in hosted else p_visit
            p *= chance if host_wins else 1 - chance
            won, lost = won + host_wins, lost + (not host_wins)
            if host_won is None and 4 in (won, lost):
                host_won = won == 4
        total += p if host_won else 0.0
    return total


def test_series_odds_by_hand() -> None:
    # Equal chances everywhere: P(win 4 before losing 4) = p^4 (1 + 4q + 10q^2 + 20q^3).
    assert float(sim.series_win_probability(0.6, 0.6, 7, (1, 2, 5, 7))) == pytest.approx(
        0.6**4 * (1 + 4 * 0.4 + 10 * 0.16 + 20 * 0.064))
    assert float(sim.series_win_probability(0.5, 0.5, 7, (1, 2, 5, 7))) == pytest.approx(0.5)
    assert float(sim.series_win_probability(0.5, 0.5, 7, (1, 2, 5, 7), (3, 0))) == pytest.approx(1 - 0.5**4)
    assert float(sim.series_win_probability(0.5, 0.5, 7, (1, 2, 5, 7), (4, 2))) == 1.0
    assert float(sim.series_win_probability(0.5, 0.5, 7, (1, 2, 5, 7), (1, 4))) == 0.0


@pytest.mark.parametrize("score", [(0, 0), (1, 1), (2, 0), (0, 3), (3, 3)])
def test_series_odds_match_enumeration(score: tuple[int, int]) -> None:
    hosted = {1, 2, 5, 7}
    assert float(sim.series_win_probability(0.62, 0.47, 7, (1, 2, 5, 7), score)) == pytest.approx(
        brute_force(0.62, 0.47, hosted, score))


def test_series_odds_work_on_arrays() -> None:
    p_host, p_visit = np.array([[0.5, 0.7], [0.6, 0.4]]), np.array([[0.5, 0.6], [0.55, 0.3]])
    table = sim.series_win_probability(p_host, p_visit, 7, (1, 2, 5, 7))
    assert table.shape == (2, 2)
    assert table[1, 0] == pytest.approx(float(sim.series_win_probability(0.6, 0.55, 7, (1, 2, 5, 7))))


# --- A small league -----------------------------------------------------------------------------

# Two conferences of two five-team divisions; every pair meets twice, once at each rink.
CONFERENCES = ("Eastern",) * 10 + ("Western",) * 10
DIVISIONS = ("Atlantic",) * 5 + ("Metropolitan",) * 5 + ("Central",) * 5 + ("Pacific",) * 5
LEAGUE = League(tuple(range(1, 21)), CONFERENCES, DIVISIONS)
PAIRS = [(a, b) for a in range(20) for b in range(20) if a != b]
ORDER = np.random.default_rng(3).permutation(len(PAIRS))
SCHEDULE = Schedule([PAIRS[k][0] for k in ORDER], [PAIRS[k][1] for k in ORDER])
STRENGTH = np.linspace(0.2, -0.2, 20)  # team 0 is the best, team 19 the worst


def posterior(spread: float = 0.08) -> RatingsPosterior:
    teams = len(LEAGUE.teams)
    ratings = Ratings(LEAGUE.teams, tuple(STRENGTH / 2), tuple(STRENGTH / 2), math.log(2.9), 0.05)
    scale = np.zeros((2 + 2 * teams, 2 + 2 * teams))
    scale[2:, 2:] = spread * np.eye(2 * teams)
    return RatingsPosterior(ratings, scale)


def inputs(played: int = 0, results: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
           spread: float = 0.08, playoff_wins: dict[tuple[int, int], int] | None = None) -> sim.SeasonInputs:
    games = len(SCHEDULE)
    home_goals, away_goals, end = results if results is not None else (
        np.zeros(games, dtype=np.int64), np.zeros(games, dtype=np.int64), np.full(games, UNPLAYED))
    end = np.where(np.arange(games) < played, end, UNPLAYED)
    return sim.SeasonInputs(
        league=LEAGUE, schedule=SCHEDULE, home_goals=home_goals, away_goals=away_goals, end=end,
        home_ice=np.ones(games), adjustment=np.zeros((games, 2)), playoff_adjustment=np.zeros((20, 20, 2)),
        posterior=posterior(spread), model=MODEL, playoff_wins=playoff_wins or {},
    )


def run(season: sim.SeasonInputs, n: int = 300, seed: int = 5, scale: float = 1.0) -> sim.Simulation:
    return sim.simulate(season, RULES, FORMAT, n, seed, uncertainty_scale=scale, grid_step=0.04)


@pytest.fixture(scope="module")
def season_run() -> sim.Simulation:
    return run(inputs())


def test_simulated_standings_total_the_right_points(season_run: sim.Simulation) -> None:
    final = season_run.final
    games = len(SCHEDULE)
    assert (final.games_played == 38).all()
    assert (final.wins.sum(axis=1) == games).all()  # one winner a game
    assert (final.points == 2 * final.wins + final.ot_losses).all()
    assert (final.points.sum(axis=1) == 2 * games + final.ot_losses.sum(axis=1)).all()
    assert (final.wins + final.losses + final.ot_losses == final.games_played).all()
    assert (final.goals_for.sum(axis=1) == final.goals_against.sum(axis=1)).all()
    assert 0.18 < final.ot_losses.sum(axis=1).mean() / games < 0.30  # about as many ties as the model's


def test_the_projected_record_covers_the_schedule_and_gives_the_points(season_run: sim.Simulation) -> None:
    table = season_run.summary()
    assert (table["wins_mean"] + table["losses_mean"] + table["ot_losses_mean"]).to_numpy() == pytest.approx(38)
    projected = 2 * table["wins_mean"] + table["ot_losses_mean"]  # RULES: 2 points a win, 1 an overtime loss
    assert projected.to_numpy() == pytest.approx(table["points_mean"].to_numpy())


def test_every_season_seeds_sixteen_clubs_and_crowns_one(season_run: sim.Simulation) -> None:
    made = season_run.series_won >= 0
    assert (made.sum(axis=1) == 16).all()
    assert ((season_run.series_won == 4).sum(axis=1) == 1).all()
    assert (np.where(made, season_run.series_won, 0).sum(axis=1) == 15).all()  # 8 + 4 + 2 + 1 series
    table = season_run.summary()
    assert table["playoffs"].sum() == pytest.approx(16)
    assert table["series_4"].sum() == pytest.approx(1)
    assert table[tiebreakers.PRESIDENTS_TROPHY].sum() == pytest.approx(1)
    assert table[tiebreakers.DIVISION_TITLE].sum() == pytest.approx(4)


def test_better_teams_finish_higher(season_run: sim.Simulation) -> None:
    table = season_run.summary()
    assert table["points_mean"].iloc[0] > table["points_mean"].iloc[9] > table["points_mean"].iloc[19]
    assert table["playoffs"].iloc[0] > 0.85  # its division holds the five best teams
    # Eight of ten clubs a conference qualify, and team 19 is in the weaker of its two divisions.
    assert table["playoffs"].iloc[0] > table["playoffs"].iloc[19]
    assert table["series_4"].iloc[0] > table["series_4"].iloc[19]


def finished_season() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Made-up results for every game, to feed in as if they had been played."""
    rng = np.random.default_rng(9)
    home_goals = rng.integers(0, 6, len(SCHEDULE))
    away_goals = rng.integers(0, 6, len(SCHEDULE))
    end = np.full(len(SCHEDULE), derived.REGULATION)
    tied = home_goals == away_goals
    home_goals[tied] += 1
    end[tied] = np.where(rng.random(tied.sum()) < 0.6, derived.OVERTIME, derived.SHOOTOUT)
    return home_goals, away_goals, end


def test_a_finished_season_is_reproduced_in_every_simulated_season() -> None:
    results = finished_season()
    played = inputs(played=len(SCHEDULE), results=results)
    actual = Standings(LEAGUE, SCHEDULE, *results, RULES)
    seeding = FORMAT.seed(actual, RULES, None)
    simulation = run(played, n=40)
    for name in ("points", "wins", "regulation_wins", "regulation_ot_wins", "goals_for", "goals_against"):
        assert (getattr(simulation.final, name) == getattr(actual.record, name)).all(), name
    made = np.zeros(20, dtype=bool)
    made[list(seeding.bracket)] = True
    assert ((simulation.series_won >= 0) == made).all()
    for name, winners in seeding.titles.items():
        expected = np.zeros(20, dtype=bool)
        expected[list(winners)] = True
        assert (simulation.titles[name] == expected).all()


def test_a_series_already_won_is_not_replayed() -> None:
    results = finished_season()
    actual = Standings(LEAGUE, SCHEDULE, *results, RULES)
    first, second = FORMAT.seed(actual, RULES, None).bracket[:2]  # a first-round series
    swept = inputs(played=len(SCHEDULE), results=results, playoff_wins={(second, first): 4})
    simulation = run(swept, n=60)
    assert (simulation.series_won[:, first] == 0).all()
    assert (simulation.series_won[:, second] >= 1).all()


def test_seasons_do_not_depend_on_how_many_are_simulated() -> None:
    few = run(inputs(played=100, results=finished_season()), n=7, seed=11)
    many = run(inputs(played=100, results=finished_season()), n=sim.BATCH + 10, seed=11)
    assert (many.final.points[:7] == few.final.points).all()
    assert (many.series_won[:7] == few.series_won).all()


def test_rating_uncertainty_spreads_the_final_points() -> None:
    season = inputs(spread=0.1)
    fixed, full = run(season, n=400, scale=0.0), run(season, n=400, scale=1.0)
    assert full.final.points.var(axis=0).mean() > 1.5 * fixed.final.points.var(axis=0).mean()
    assert fixed.uncertainty_scale == 0.0


def test_points_only_runs_match_the_full_simulation() -> None:
    season = inputs(played=150, results=finished_season())
    points = sim.simulate_points(season, RULES, 30, 13, scales=(0.0, 1.0), grid_step=0.04)
    assert (points[1.0] == run(season, n=30, seed=13, scale=1.0).final.points).all()
    assert (points[0.0] == run(season, n=30, seed=13, scale=0.0).final.points).all()


def test_the_scale_that_fits_the_spread() -> None:
    """Teams that strayed from their means exactly as far as games alone predict need no rating spread;
    straying as far as the full posterior predicts needs all of it."""
    rng = np.random.default_rng(4)
    fixed = rng.normal(0, 3, (4000, 20))
    full = rng.normal(0, 5, (4000, 20))  # games alone: variance 9; with the posterior: 25
    as_games = [sim.SpreadCheck(rng.normal(0, 3, 20), fixed, full) for _ in range(400)]
    as_posterior = [sim.SpreadCheck(rng.normal(0, 5, 20), fixed, full) for _ in range(400)]
    halfway = [sim.SpreadCheck(rng.normal(0, math.sqrt(9 + 0.25 * 16), 20), fixed, full) for _ in range(400)]
    assert sim.fit_uncertainty_scale(as_games) == pytest.approx(0.0, abs=0.12)
    assert sim.fit_uncertainty_scale(as_posterior) == pytest.approx(1.0, abs=0.05)
    assert sim.fit_uncertainty_scale(halfway) == pytest.approx(0.5, abs=0.06)
    assert sim.fit_uncertainty_scale([]) is None


def test_home_ice_by_seed_then_by_record() -> None:
    results = finished_season()
    standings = Standings(LEAGUE, SCHEDULE, *results, RULES)
    better, worse = sorted((0, 5), key=lambda team: -standings.record.points[team])
    assert standings.record.points[better] > standings.record.points[worse]
    # A wild card (seed rank 4) with the better record still yields home ice in the first two rounds...
    assert not sim.has_home_ice((better, 4), (worse, 2), 1, standings, RULES, FORMAT, None)
    # ...but not in the conference final, where the better record decides.
    assert sim.has_home_ice((better, 4), (worse, 2), 2, standings, RULES, FORMAT, None)
