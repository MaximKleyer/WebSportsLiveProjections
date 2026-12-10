"""Edge and expected return of a bet against the market.

Probabilities here are of winning given the bet is decided: a push returns the stake, so it
neither wins nor loses. A market's two no-vig probabilities are already on that footing.
"""

from core.betting.odds import decimal_odds


def edge(model_probability: float, market_probability: float) -> float:
    """Model probability minus the market's no-vig probability of the same outcome."""
    return model_probability - market_probability


def expected_return(win_probability: float, american: int) -> float:
    """Expected profit per unit staked at this price."""
    return win_probability * decimal_odds(american) - 1
