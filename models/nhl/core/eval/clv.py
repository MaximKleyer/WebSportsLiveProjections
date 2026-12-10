"""Closing line value (CLV) of a bet.

The closing line is the market's last word before puck drop and the best available estimate
of the true probability. A bet's CLV is its expected return if the closing no-vig probability
is the truth: p_close x decimal odds taken - 1. Positive CLV on average means the bets beat the
market's final price, which is the usual sign of a real edge long before results can show it.

The closing probability is the consensus of every book whose closing quotes cover both sides of
the bet's market at the bet's line: the mean of their no-vig probabilities.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean, median

from core.betting.lines import MarketPair
from core.betting.markets import pair_key
from core.betting.odds import american_odds, decimal_odds, no_vig_probabilities


@dataclass(frozen=True)
class Close:
    probability: float  # consensus no-vig closing probability of the bet's side
    price: int  # median closing price of that side across those books


def closing(
    market: str, side: str, line: float | None, closing_pairs: Sequence[MarketPair], vig_removal: str
) -> Close | None:
    """The closing consensus for one side of a market at a line, or None if no book closed that market there."""
    wanted = (market, pair_key(market, side, line))
    probabilities, prices = [], []
    for pair in closing_pairs:
        if pair.first.key[1:] != wanted:  # (market, line) at any book
            continue
        quote = pair.first if pair.first.side == side else pair.second
        probabilities.append(no_vig_probabilities(pair.prices, vig_removal)[0 if quote is pair.first else 1])
        prices.append(decimal_odds(quote.price_american))
    if not probabilities:
        return None
    return Close(mean(probabilities), american_odds(median(prices)))


def closing_line_value(price: int, closing_probability: float) -> float:
    """Expected return per unit staked at `price`, if the closing probability is the truth."""
    return closing_probability * decimal_odds(price) - 1
