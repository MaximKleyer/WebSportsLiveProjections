"""Which quotes to bet, and how much.

Every two-sided market at a book is priced against the model: the edge on a side is the
model's probability of winning (given the bet is decided) minus the market's no-vig
probability. A side is flagged when its edge reaches `min_edge` and fractional Kelly gives it a
stake. At most one bet is kept per game, market and side: the one with the best expected return
across books and lines.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from core.betting.edge import edge, expected_return
from core.betting.kelly import stake_fraction
from core.betting.lines import MarketLine, MarketPair
from core.betting.odds import no_vig_probabilities


@dataclass(frozen=True)
class BettingRules:
    vig_removal: str
    min_edge: float
    kelly_multiplier: float
    max_stake_fraction: float


@dataclass(frozen=True)
class Candidate:
    quote: MarketLine
    model_probability: float  # of winning, given the bet is decided
    market_probability: float  # no-vig, from the same book's quotes on both sides
    edge: float
    expected_return: float  # per unit staked
    stake_fraction: float  # of bankroll


# The model's probability that a quote wins, given the bet is decided.
Pricing = Callable[[MarketLine], float]


def price_pair(pair: MarketPair, model: Pricing, rules: BettingRules) -> list[Candidate]:
    """Both sides of one market at one book, against the model."""
    market_probabilities = no_vig_probabilities(pair.prices, rules.vig_removal)
    candidates = []
    for quote, market_probability in zip((pair.first, pair.second), market_probabilities):
        probability = model(quote)
        candidates.append(Candidate(
            quote=quote,
            model_probability=probability,
            market_probability=market_probability,
            edge=edge(probability, market_probability),
            expected_return=expected_return(probability, quote.price_american),
            stake_fraction=stake_fraction(
                probability, quote.price_american, rules.kelly_multiplier, rules.max_stake_fraction
            ),
        ))
    return candidates


def choose(candidates: Sequence[Candidate], rules: BettingRules) -> list[Candidate]:
    """The flagged bets: edge at least `min_edge` and a stake, the best one per game, market and side."""
    best: dict[tuple[int, str, str], Candidate] = {}
    for candidate in candidates:
        if candidate.edge < rules.min_edge or candidate.stake_fraction <= 0:
            continue
        key = (candidate.quote.game_id, candidate.quote.market, candidate.quote.side)
        if key not in best or candidate.expected_return > best[key].expected_return:
            best[key] = candidate
    return sorted(best.values(), key=lambda c: (c.quote.game_id, c.quote.market, c.quote.side))
