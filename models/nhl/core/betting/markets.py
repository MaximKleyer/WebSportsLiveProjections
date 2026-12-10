"""The three markets and how a bet on one is graded against a final score.

Every market reads the final score, overtime and the shootout included: a game tied after
regulation ends k + 1 to k (the overtime goal, or +1 for the shootout winner). So an
overtime or shootout win is a one-goal margin on the puck line, and that goal counts toward
the total.

A side's line is its own: on the puck line the home team at -1.5 and the away team at +1.5
are the two sides of one market. A total's line is the same for over and under.
"""

from collections.abc import Mapping
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

MONEYLINE, PUCK_LINE, TOTAL = "ml", "puckline", "total"
SIDES: Mapping[str, tuple[str, str]] = {MONEYLINE: ("home", "away"), PUCK_LINE: ("home", "away"), TOTAL: ("over", "under")}
Result = Literal["win", "push", "loss"]


def check(market: str, side: str, line: float | None) -> None:
    """Reject a market, side and line that do not belong together."""
    if market not in SIDES or side not in SIDES[market]:
        raise ValueError(f"no side {side!r} in market {market!r}")
    if (market == MONEYLINE) != (line is None):
        raise ValueError(f"{market} {'takes no' if market == MONEYLINE else 'needs a'} line")


def margin(market: str, side: str, line: float | None, home_goals: ArrayLike, away_goals: ArrayLike) -> np.ndarray:
    """How far a bet is in front at a final score: above zero it wins, at zero it pushes.

    Works on arrays of final scores.
    """
    check(market, side, line)
    home, away = np.asarray(home_goals, dtype=float), np.asarray(away_goals, dtype=float)
    if market == TOTAL:
        over = home + away - line
        return over if side == "over" else -over
    lead = home - away if side == "home" else away - home
    return lead if market == MONEYLINE else lead + line


def grade(market: str, side: str, line: float | None, home_goals: int, away_goals: int) -> Result:
    """The result of a bet at a final score."""
    ahead = float(margin(market, side, line, home_goals, away_goals))
    return "win" if ahead > 0 else ("push" if ahead == 0 else "loss")


def pair_key(market: str, side: str, line: float | None) -> float | None:
    """What the two sides of one market share: nothing on the moneyline, the total's line, and
    the home team's handicap on the puck line (home -1.5 pairs with away +1.5)."""
    check(market, side, line)
    if market == MONEYLINE:
        return None
    if market == PUCK_LINE and side == "away":
        return -line
    return line
