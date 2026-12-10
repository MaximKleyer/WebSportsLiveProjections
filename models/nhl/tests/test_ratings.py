import math

import numpy as np
import pandas as pd
import pytest

from core.ratings.poisson_ratings import (
    Prior,
    Ratings,
    RatingsConfig,
    RatingsPosterior,
    fit_ratings,
    games_since,
    goals_share,
    ratings_posterior,
)
from core.ratings.priors import opening_prior, season_prior

TEAMS = (1, 2, 3, 4, 5, 6)
TRUE_OFFENSE = np.array([0.20, 0.10, 0.00, -0.05, -0.10, -0.15])
TRUE_DEFENSE = np.array([0.15, -0.05, 0.10, 0.00, -0.10, -0.10])
INTERCEPT, HOME = math.log(2.8), 0.08
NO_DECAY = 1e9
LEAGUE_AVERAGE = Prior(INTERCEPT, HOME, {}, {})


def config(xg_weight: float = 0.0, prior_games: float = 1e-6, half_life: float = NO_DECAY) -> RatingsConfig:
    return RatingsConfig(half_life_games=half_life, xg_weight=xg_weight, prior_games=prior_games,
                         tolerance=1e-10, max_iterations=50)


def simulate(games: int, seed: int = 5, xg: bool = False) -> pd.DataFrame:
    """Team-game rows from a round robin with Poisson goals at the true ratings."""
    rng = np.random.default_rng(seed)
    rows = []
    for game in range(games):
        home, away = rng.choice(len(TEAMS), size=2, replace=False)
        for attacker, defender, is_home in ((home, away, 1), (away, home, 0)):
            mean = math.exp(INTERCEPT + HOME * is_home + TRUE_OFFENSE[attacker] - TRUE_DEFENSE[defender])
            rows.append({
                "game_id": game, "attacker": TEAMS[attacker], "defender": TEAMS[defender], "is_home": is_home,
                "goals": rng.poisson(mean), "xg": 0.7 * mean if xg else np.nan, "age_games": 0.0,
            })
    return pd.DataFrame(rows)


def test_recovers_the_true_ratings() -> None:
    ratings = fit_ratings(simulate(20000), TEAMS, LEAGUE_AVERAGE, 0.0, config())  # standard errors ~0.007
    assert np.array(ratings.offense) == pytest.approx(TRUE_OFFENSE - TRUE_OFFENSE.mean(), abs=0.03)
    assert np.array(ratings.defense) == pytest.approx(TRUE_DEFENSE - TRUE_DEFENSE.mean(), abs=0.03)
    assert ratings.home == pytest.approx(HOME, abs=0.03)
    assert ratings.intercept == pytest.approx(INTERCEPT + TRUE_OFFENSE.mean() - TRUE_DEFENSE.mean(), abs=0.03)


def test_offense_and_defense_sum_to_zero() -> None:
    ratings = fit_ratings(simulate(300), TEAMS, LEAGUE_AVERAGE, 0.0, config())
    assert sum(ratings.offense) == pytest.approx(0.0, abs=1e-12)
    assert sum(ratings.defense) == pytest.approx(0.0, abs=1e-12)


def test_expected_goals_formula() -> None:
    ratings = Ratings(TEAMS, (0.2, -0.2, 0, 0, 0, 0), (0.1, -0.1, 0, 0, 0, 0), math.log(3.0), 0.05)
    home, away = ratings.expected_goals(1, 2)
    assert home == pytest.approx(3.0 * math.exp(0.05 + 0.2 + 0.1))
    assert away == pytest.approx(3.0 * math.exp(-0.2 - 0.1))


def test_without_games_the_ratings_are_the_prior() -> None:
    prior = Prior(math.log(3.0), 0.06, {1: 0.1, 2: -0.1}, {3: 0.05, 4: -0.05})
    empty = simulate(1).iloc[0:0]
    ratings = fit_ratings(empty, TEAMS, prior, 0.0, config(prior_games=20))
    assert ratings.offense[:2] == pytest.approx((0.1, -0.1))
    assert ratings.defense[2:4] == pytest.approx((0.05, -0.05))
    assert (ratings.intercept, ratings.home) == pytest.approx((math.log(3.0), 0.06))


def test_the_prior_fades_as_games_accumulate() -> None:
    wrong_prior = Prior(INTERCEPT, HOME, {1: -0.5}, {})  # the best offense, believed the worst
    games = simulate(600)
    early = fit_ratings(games, TEAMS, wrong_prior, prior_age_games=0.0, config=config(prior_games=200, half_life=30))
    late = fit_ratings(games, TEAMS, wrong_prior, prior_age_games=300.0, config=config(prior_games=200, half_life=30))
    assert early.offense[0] < late.offense[0]
    assert late.offense[0] == pytest.approx(TRUE_OFFENSE[0] - TRUE_OFFENSE.mean(), abs=0.08)


def test_recent_games_count_more() -> None:
    old = simulate(400, seed=1).assign(age_games=300.0)
    recent = simulate(400, seed=2).assign(age_games=0.0)
    recent.loc[recent["attacker"] == 1, "goals"] = 0  # team 1 stopped scoring recently
    fitted = fit_ratings(pd.concat([old, recent]), TEAMS, LEAGUE_AVERAGE, 0.0, config(half_life=30))
    unweighted = fit_ratings(pd.concat([old, recent]), TEAMS, LEAGUE_AVERAGE, 0.0, config())
    assert fitted.offense[0] < unweighted.offense[0]


def test_xg_observations_carry_their_weight() -> None:
    games = simulate(400, xg=True)
    games["goals"] = np.where(games["attacker"] == 1, games["goals"] // 3, games["goals"])  # team 1 finishes badly
    goals_only = fit_ratings(games, TEAMS, LEAGUE_AVERAGE, 0.0, config(xg_weight=0.0))
    blended = fit_ratings(games, TEAMS, LEAGUE_AVERAGE, 0.0, config(xg_weight=0.6))
    assert goals_only.xg_intercept is None
    assert blended.xg_intercept == pytest.approx(math.log(0.7 * 2.8), abs=0.1)
    assert blended.offense[0] > goals_only.offense[0]  # xG still rates team 1's chances


def test_games_since_counts_team_games_on_later_dates() -> None:
    dates = pd.Series(["2024-10-08", "2024-10-08", "2024-10-09", "2024-10-11"])  # one entry per game
    # Four teams: a game is two team-games, half a game per team. Two games follow the 8th, one follows the 9th.
    assert games_since(dates, n_teams=4).to_dict() == {"2024-10-08": 1.0, "2024-10-09": 0.5, "2024-10-11": 0.0}
    assert games_since(pd.Series([], dtype=str), n_teams=4).empty


def test_goals_share_weighs_each_source_by_its_weight_times_its_mean() -> None:
    flat = (0.0,) * len(TEAMS)
    blended = Ratings(TEAMS, flat, flat, math.log(3.0), 0.0, xg_intercept=math.log(2.0))
    assert goals_share(blended, xg_weight=0.6) == pytest.approx(0.4 * 3.0 / (0.4 * 3.0 + 0.6 * 2.0))
    assert goals_share(blended, xg_weight=0.0) == 1.0
    assert goals_share(Ratings(TEAMS, flat, flat, math.log(3.0), 0.0), xg_weight=0.6) == 1.0  # no xG in the fit


def test_goals_share_is_how_much_of_a_goalie_reaches_the_defense_rating() -> None:
    games = simulate(3000, xg=True)
    base = fit_ratings(games, TEAMS, LEAGUE_AVERAGE, 0.0, config(xg_weight=0.6))
    saved = 0.2  # a goalie behind team 1 removes 18% of the goals its defense gives up; xG does not see him
    helped = games.assign(goals=np.where(games["defender"] == 1, games["goals"] * math.exp(-saved), games["goals"]))
    with_goalie = fit_ratings(helped, TEAMS, LEAGUE_AVERAGE, 0.0, config(xg_weight=0.6))
    gain = (with_goalie.defense[0] - with_goalie.defense[1]) - (base.defense[0] - base.defense[1])
    share = goals_share(base, xg_weight=0.6)
    assert 0.4 < share < 0.6
    assert gain == pytest.approx(share * saved, abs=0.01)
    goals_only = fit_ratings(helped, TEAMS, LEAGUE_AVERAGE, 0.0, config(xg_weight=0.0))
    goals_only_base = fit_ratings(games, TEAMS, LEAGUE_AVERAGE, 0.0, config(xg_weight=0.0))
    whole = (goals_only.defense[0] - goals_only.defense[1]) - (goals_only_base.defense[0] - goals_only_base.defense[1])
    assert whole == pytest.approx(saved, abs=0.01)  # without xG the rating absorbs all of him


def test_warm_start_changes_nothing() -> None:
    games = simulate(500)
    cold = fit_ratings(games, TEAMS, LEAGUE_AVERAGE, 0.0, config())
    warm = fit_ratings(games, TEAMS, LEAGUE_AVERAGE, 0.0, config(), start=cold)
    assert warm.offense == pytest.approx(cold.offense, abs=1e-9)


def test_unrated_teams_are_an_error() -> None:
    with pytest.raises(ValueError):
        fit_ratings(simulate(10), TEAMS[:3], LEAGUE_AVERAGE, 0.0, config())


def test_season_prior_regresses_and_follows_predecessors() -> None:
    last = Ratings((1, 2, 53), (0.2, -0.1, -0.1), (0.1, 0.0, -0.1), math.log(2.9), 0.07)
    prior = season_prior(last, teams=(1, 2, 59, 99), regression=0.5, predecessors={59: 53})
    assert prior.offense == pytest.approx({1: 0.1, 2: -0.05, 59: -0.05, 99: 0.0})
    assert prior.defense == pytest.approx({1: 0.05, 2: 0.0, 59: -0.05, 99: 0.0})
    assert (prior.intercept, prior.home) == (math.log(2.9), 0.07)  # league level carries over


def test_opening_prior_is_league_average() -> None:
    prior = opening_prior(goals_per_game=2.8, home_advantage=0.07)
    assert prior.intercept == pytest.approx(math.log(2.8))
    assert (prior.home, prior.offense, prior.defense) == (0.07, {}, {})


# --- Posterior uncertainty ----------------------------------------------------------------------


def posterior_of(games: pd.DataFrame, cfg: RatingsConfig | None = None, prior: Prior = LEAGUE_AVERAGE) -> RatingsPosterior:
    cfg = cfg or config()
    fitted = fit_ratings(games, TEAMS, prior, 0.0, cfg)
    return ratings_posterior(games, TEAMS, prior, 0.0, cfg, fitted)


def test_the_posterior_spread_is_the_spread_of_refits_on_simulated_data() -> None:
    """Refit many datasets drawn from the fitted ratings: the ratings scatter as the posterior says."""
    games = simulate(400, seed=1)
    posterior = posterior_of(games)
    fitted = posterior.ratings
    index = {team: position for position, team in enumerate(TEAMS)}
    attack, defend = games["attacker"].map(index), games["defender"].map(index)
    means = np.exp(fitted.intercept + fitted.home * games["is_home"] + np.array(fitted.offense)[attack]
                   - np.array(fitted.defense)[defend])
    rng = np.random.default_rng(2)
    refits = []
    for _ in range(300):
        again = fit_ratings(games.assign(goals=rng.poisson(means)), TEAMS, LEAGUE_AVERAGE, 0.0, config(), start=fitted)
        refits.append([again.home, again.offense[0], again.offense[4], again.defense[2]])
    sd = posterior.sd
    teams = len(TEAMS)
    assert np.std(refits, axis=0) == pytest.approx([sd[1], sd[2], sd[2 + 4], sd[2 + teams + 2]], rel=0.15)


def test_draws_centre_on_the_fit_and_keep_ratings_summing_to_zero() -> None:
    posterior = posterior_of(simulate(400, seed=3))
    draws = posterior.draw(20000, np.random.default_rng(4))
    teams = len(TEAMS)
    assert draws.offense.sum(axis=1) == pytest.approx(0.0, abs=1e-9)
    assert draws.defense.sum(axis=1) == pytest.approx(0.0, abs=1e-9)
    assert draws.offense.mean(axis=0) == pytest.approx(posterior.ratings.offense, abs=0.005)
    assert draws.offense.std(axis=0) == pytest.approx(posterior.sd[2 : 2 + teams], rel=0.03)
    assert draws.home.std() == pytest.approx(posterior.sd[1], rel=0.03)
    fixed = posterior.at_fitted(3)
    assert fixed.defense == pytest.approx(np.tile(posterior.ratings.defense, (3, 1)))


def test_uncertainty_shrinks_with_games_and_grows_with_their_age() -> None:
    teams = len(TEAMS)
    few, many = posterior_of(simulate(100, seed=5)), posterior_of(simulate(1600, seed=5))
    assert many.sd[2 : 2 + teams] == pytest.approx(few.sd[2 : 2 + teams] / 4, rel=0.15)  # 16 times the games
    games = simulate(400, seed=6)
    fresh = posterior_of(games, config(half_life=30))
    aged = posterior_of(games.assign(age_games=60.0), config(half_life=30))  # every game counts a quarter
    assert aged.sd[2:] == pytest.approx(2 * fresh.sd[2:], rel=0.02)


def test_before_any_game_the_prior_alone_bounds_the_ratings() -> None:
    empty = simulate(1).iloc[0:0]
    weak, strong = (posterior_of(empty, config(prior_games=games)) for games in (10, 40))
    assert strong.sd[2:] == pytest.approx(weak.sd[2:] / 2, rel=1e-6)  # four times the pseudo-games
    assert 0.05 < float(strong.sd[2]) < 0.2
