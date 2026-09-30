"""Odds, vig removal, edge, Kelly sizing and bet selection, against hand-computed cases."""

import pytest

from core.betting import markets
from core.betting.bets import BettingRules, Candidate, choose, price_pair
from core.betting.edge import edge, expected_return
from core.betting.kelly import kelly_fraction, stake_fraction
from core.betting.lines import MarketLine, MarketPair
from core.betting.odds import american_odds, decimal_odds, implied_probability, no_vig_probabilities, overround

RULES = BettingRules(vig_removal="multiplicative", min_edge=0.025, kelly_multiplier=0.25, max_stake_fraction=0.02)


# --- Odds -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(("american", "decimal"), [(150, 2.5), (100, 2.0), (-100, 2.0), (-120, 1 + 100 / 120), (-250, 1.4)])
def test_decimal_odds_by_hand(american: int, decimal: float) -> None:
    assert decimal_odds(american) == pytest.approx(decimal)
    assert american_odds(decimal) == (100 if american == -100 else american)
    assert implied_probability(american) == pytest.approx(1 / decimal)


@pytest.mark.parametrize("american", [0, 50, -99, 99])
def test_prices_between_minus_100_and_100_are_not_american(american: int) -> None:
    with pytest.raises(ValueError, match="American"):
        decimal_odds(american)


def test_multiplicative_vig_removal_by_hand() -> None:
    # -110 / -110: each implies 0.52381, 4.76% over; both become exactly one half.
    assert overround([-110, -110]) == pytest.approx(2 * 110 / 210 - 1)
    assert no_vig_probabilities([-110, -110]) == pytest.approx((0.5, 0.5))
    # -150 / +130: 0.6 and 0.434783, summing to 1.034783; divided through.
    assert no_vig_probabilities([-150, 130]) == pytest.approx((0.6 / 1.034783, 0.434783 / 1.034783), abs=1e-6)
    assert sum(no_vig_probabilities([-150, 130, 400])) == pytest.approx(1.0)


def test_vig_removal_needs_every_outcome_and_a_known_method() -> None:
    with pytest.raises(ValueError, match="every outcome"):
        no_vig_probabilities([-110])
    with pytest.raises(ValueError, match="unknown vig removal"):
        no_vig_probabilities([-110, -110], method="power")


# --- Edge and Kelly -------------------------------------------------------------------------------


def test_edge_is_model_minus_market() -> None:
    assert edge(0.55, 0.52) == pytest.approx(0.03)
    assert edge(0.45, 0.52) == pytest.approx(-0.07)


def test_expected_return_by_hand() -> None:
    assert expected_return(0.55, 100) == pytest.approx(0.10)  # win 1 at 55%, lose 1 at 45%
    assert expected_return(0.5, -110) == pytest.approx(0.5 * (1 + 100 / 110) - 1)


@pytest.mark.parametrize(
    ("probability", "american", "kelly"),
    [
        (0.55, 100, 0.10),  # (1 x 0.55 - 0.45) / 1
        (0.40, 200, 0.10),  # (2 x 0.40 - 0.60) / 2
        (0.60, -150, (2 / 3 * 0.60 - 0.40) / (2 / 3)),
        (0.45, 100, 0.0),  # no edge: no bet
        (0.50, -110, 0.0),
    ],
)
def test_kelly_fraction_by_hand(probability: float, american: int, kelly: float) -> None:
    assert kelly_fraction(probability, american) == pytest.approx(kelly)


def test_quarter_kelly_and_the_cap() -> None:
    assert stake_fraction(0.52, 100, multiplier=0.25, cap=0.02) == pytest.approx(0.25 * 0.04)  # 1% of bankroll
    assert stake_fraction(0.55, 100, multiplier=0.25, cap=0.02) == 0.02  # a quarter of 10% is 2.5%: capped
    assert stake_fraction(0.40, 100, multiplier=0.25, cap=0.02) == 0.0


def test_kelly_rejects_impossible_inputs() -> None:
    with pytest.raises(ValueError):
        kelly_fraction(1.2, 100)
    with pytest.raises(ValueError):
        stake_fraction(0.5, 100, multiplier=0.0, cap=0.02)


# --- Markets --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("market", "side", "line", "score", "result"),
    [
        ("ml", "home", None, (3, 2), "win"),
        ("ml", "away", None, (3, 2), "loss"),
        ("puckline", "home", -1.5, (3, 2), "loss"),  # an overtime win is a one-goal margin
        ("puckline", "away", 1.5, (3, 2), "win"),
        ("puckline", "home", -1.5, (4, 2), "win"),
        ("puckline", "away", -1.0, (1, 2), "push"),
        ("total", "over", 5.5, (3, 2), "loss"),
        ("total", "under", 5.5, (3, 2), "win"),
        ("total", "over", 5.0, (3, 2), "push"),
        ("total", "over", 4.5, (3, 2), "win"),  # the overtime or shootout goal counts
    ],
)
def test_grading_by_hand(market: str, side: str, line: float | None, score: tuple[int, int], result: str) -> None:
    assert markets.grade(market, side, line, *score) == result


@pytest.mark.parametrize(
    ("market", "side", "line"),
    [("ml", "over", None), ("total", "home", 5.5), ("ml", "home", -1.5), ("puckline", "home", None), ("spread", "home", 1.5)],
)
def test_sides_and_lines_must_belong_to_their_market(market: str, side: str, line: float | None) -> None:
    with pytest.raises(ValueError):
        markets.check(market, side, line)


def test_the_two_sides_of_a_market_share_a_key() -> None:
    assert markets.pair_key("puckline", "home", -1.5) == markets.pair_key("puckline", "away", 1.5) == -1.5
    assert markets.pair_key("puckline", "home", 1.5) == markets.pair_key("puckline", "away", -1.5) == 1.5
    assert markets.pair_key("total", "over", 6.5) == markets.pair_key("total", "under", 6.5) == 6.5
    assert markets.pair_key("ml", "home", None) is None


# --- Choosing bets --------------------------------------------------------------------------------


def quote(side: str, price: int, *, market: str = "ml", line: float | None = None, book: str = "a", game: int = 1) -> MarketLine:
    return MarketLine(game, book, market, side, line, price, "2024-10-08T18:00:00Z")


def test_price_pair_by_hand() -> None:
    pair = MarketPair(quote("home", -110), quote("away", -110))
    home, away = price_pair(pair, lambda q: 0.56 if q.side == "home" else 0.44, RULES)
    assert (home.market_probability, away.market_probability) == pytest.approx((0.5, 0.5))
    assert (home.edge, away.edge) == pytest.approx((0.06, -0.06))
    assert home.expected_return == pytest.approx(0.56 * (1 + 100 / 110) - 1)
    # Kelly: b = 100 / 110; (b x 0.56 - 0.44) / b = 7.6% of bankroll; a quarter of it is 1.9%.
    assert home.stake_fraction == pytest.approx(0.25 * (100 / 110 * 0.56 - 0.44) / (100 / 110))
    assert home.stake_fraction == pytest.approx(0.019)
    assert away.stake_fraction == 0.0


def candidate(side: str, edge_: float, expected: float, stake: float, **kwargs: object) -> Candidate:
    return Candidate(quote(side, 110, **kwargs), 0.5 + edge_, 0.5, edge_, expected, stake)


def test_choose_keeps_edges_at_the_threshold_with_a_stake() -> None:
    chosen = choose(
        [
            candidate("home", 0.025, 0.05, 0.01),  # exactly the threshold: flagged
            candidate("away", 0.024, 0.05, 0.01, game=2),  # just under
            candidate("home", 0.05, -0.01, 0.0, game=3),  # an edge on paper, but no stake at this price
        ],
        RULES,
    )
    assert [(c.quote.game_id, c.quote.side) for c in chosen] == [(1, "home")]


def test_choose_keeps_the_best_price_per_game_market_and_side() -> None:
    chosen = choose(
        [
            candidate("home", 0.03, 0.04, 0.01, book="a"),
            candidate("home", 0.04, 0.07, 0.01, book="b"),
            candidate("over", 0.03, 0.05, 0.01, market="total", line=6.0),
            candidate("over", 0.03, 0.06, 0.01, market="total", line=6.5),
        ],
        RULES,
    )
    assert [(c.quote.market, c.quote.book, c.quote.line) for c in chosen] == [("ml", "b", None), ("total", "a", 6.5)]
