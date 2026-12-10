"""American odds, and the market's probabilities with the bookmaker's margin taken out.

An American price of +150 pays 150 on 100 staked; -120 pays 100 on 120 staked. Decimal odds
are the total return per unit staked, stake included.
"""

from collections.abc import Sequence

MULTIPLICATIVE = "multiplicative"


def check_price(american: int) -> None:
    if not (american <= -100 or american >= 100):
        raise ValueError(f"not an American price: {american}")


def decimal_odds(american: int) -> float:
    """+150 -> 2.5, -120 -> 1.8333: what one unit staked returns if the bet wins."""
    check_price(american)
    return 1 + (american / 100 if american > 0 else 100 / -american)


def american_odds(decimal: float) -> int:
    """The nearest American price for decimal odds above 1: 2.5 -> +150, 1.8333 -> -120."""
    if decimal <= 1:
        raise ValueError(f"decimal odds must exceed 1, got {decimal}")
    return round((decimal - 1) * 100) if decimal >= 2 else -round(100 / (decimal - 1))


def implied_probability(american: int) -> float:
    """The break-even win probability of a price, margin included."""
    return 1 / decimal_odds(american)


def overround(prices: Sequence[int]) -> float:
    """The bookmaker's margin: how far the implied probabilities of every outcome exceed one."""
    return sum(implied_probability(price) for price in prices) - 1


def no_vig_probabilities(prices: Sequence[int], method: str = MULTIPLICATIVE) -> tuple[float, ...]:
    """The market's probability of each outcome of one market, from the prices of all of them.

    Multiplicative removal scales every implied probability by the same factor, so they sum to
    one.
    """
    if method != MULTIPLICATIVE:
        raise ValueError(f"unknown vig removal method {method!r}; only {MULTIPLICATIVE!r} is implemented")
    if len(prices) < 2:
        raise ValueError("vig removal needs the prices of every outcome of the market")
    implied = [implied_probability(price) for price in prices]
    return tuple(p / sum(implied) for p in implied)
