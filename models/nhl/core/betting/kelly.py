"""Fractional-Kelly stake sizing with a per-bet cap.

The Kelly fraction of a bet that pays b per unit with win probability p (given it is decided)
is (b p - (1 - p)) / b: the share of bankroll that maximizes expected log growth. A push
returns the stake, so it changes nothing. Betting a fraction of Kelly gives up a little growth
for much less variance, and the cap bounds any one bet.
"""

from core.betting.odds import decimal_odds


def kelly_fraction(win_probability: float, american: int) -> float:
    """Full Kelly share of bankroll; zero when the bet has no positive expected return."""
    if not 0 <= win_probability <= 1:
        raise ValueError(f"win probability must be in [0, 1], got {win_probability}")
    payout = decimal_odds(american) - 1
    return max((payout * win_probability - (1 - win_probability)) / payout, 0.0)


def stake_fraction(win_probability: float, american: int, multiplier: float, cap: float) -> float:
    """`multiplier` of Kelly (0.25 for quarter-Kelly), at most `cap` of bankroll."""
    if not 0 < multiplier <= 1 or not 0 < cap <= 1:
        raise ValueError("the Kelly multiplier and the cap must be in (0, 1]")
    return min(multiplier * kelly_fraction(win_probability, american), cap)
