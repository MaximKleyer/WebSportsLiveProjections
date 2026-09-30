"""`nhl bets` and `nhl settle`: flag bets from stored predictions and market lines, then settle them.

A game's bets are priced with its newest stored prediction under the current model_version and
the lines known before that prediction's as_of: the moment it was made. A game is bet on once per
model_version: `nhl daily` may predict it again later, but once any of its predictions has bets,
no later one adds to them. Settling grades each bet on the final score and records the closing
price and CLV once the game's closing lines are in.
"""

import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass

from core.betting import lines, markets
from core.betting.bets import BettingRules, Candidate, choose, price_pair
from core.betting.odds import decimal_odds
from core.config import Config
from core.data import db
from core.data.snapshots import Snapshot
from core.eval import clv
from core.game_model import derived
from core.game_model.score_dist import ScoreDist

_PREDICTION_SQL = """
SELECT p.pred_id, p.as_of, p.dist_blob, g.date FROM predictions p JOIN games g USING (game_id)
WHERE p.pred_id = (SELECT max(pred_id) FROM predictions WHERE game_id = ? AND model_version = ?)
"""
_INSERT_BET = "INSERT INTO bets (pred_id, market, side, line, price, stake) VALUES (?, ?, ?, ?, ?, ?)"
_ALREADY_BET_SQL = """
SELECT 1 FROM bets b JOIN predictions p USING (pred_id) WHERE p.game_id = ? AND p.model_version = ? LIMIT 1
"""
# Bets on finished games that still lack a result or a CLV.
_OPEN_BETS_SQL = """
SELECT b.bet_id, b.market, b.side, b.line, b.price, b.result, p.game_id, g.home_score, g.away_score
FROM bets b JOIN predictions p USING (pred_id) JOIN games g USING (game_id)
WHERE g.home_score IS NOT NULL AND (b.result IS NULL OR b.clv IS NULL)
ORDER BY b.bet_id
"""
_SETTLED_SQL = "SELECT stake, price, result, clv FROM bets WHERE result IS NOT NULL"


@dataclass(frozen=True)
class Flagged:
    game_id: int
    pred_id: int
    candidate: Candidate
    stake: float


@dataclass(frozen=True)
class FlagRun:
    flagged: list[Flagged]
    skipped: dict[int, str]  # game_id -> why no bets were looked for


@dataclass(frozen=True)
class Ledger:
    bets: int
    staked: float
    profit: float
    with_clv: int
    mean_clv: float | None


def rules(config: Config) -> BettingRules:
    return BettingRules(
        vig_removal=config["betting.vig_removal"],
        min_edge=config["betting.min_edge"],
        kelly_multiplier=config["betting.kelly_fraction"],
        max_stake_fraction=config["betting.max_stake_fraction"],
    )


def flag(conn: sqlite3.Connection, config: Config, game_ids: Sequence[int], model_version: str) -> FlagRun:
    """Price every game's markets against its prediction and write the flagged bets."""
    betting = rules(config)
    bankroll = config["betting.bankroll"]
    flagged, skipped = [], {}
    for game_id in game_ids:
        row = conn.execute(_PREDICTION_SQL, (game_id, model_version)).fetchone()
        if row is None:
            skipped[game_id] = f"no prediction stored under {model_version}"
            continue
        if conn.execute(_ALREADY_BET_SQL, (game_id, model_version)).fetchone():
            skipped[game_id] = "already bet on"
            continue
        dist = ScoreDist.from_bytes(row["dist_blob"])
        quotes = lines.known_quotes(conn, Snapshot(row["as_of"], row["date"]), game_id)
        if not quotes:
            skipped[game_id] = "no lines known before the prediction"
            continue

        def model(quote: lines.MarketLine) -> float:
            return derived.market_outcome(dist, quote.market, quote.side, quote.line).win_if_decided

        candidates = [candidate for pair in lines.pairs(quotes) for candidate in price_pair(pair, model, betting)]
        with db.transaction(conn):
            for candidate in choose(candidates, betting):
                quote = candidate.quote
                stake = candidate.stake_fraction * bankroll
                conn.execute(_INSERT_BET, (row["pred_id"], quote.market, quote.side, quote.line, quote.price_american, stake))
                flagged.append(Flagged(game_id, row["pred_id"], candidate, stake))
    return FlagRun(flagged, skipped)


def settle(conn: sqlite3.Connection, config: Config) -> int:
    """Grade bets on finished games and record their closing price and CLV. Returns how many changed."""
    vig_removal = config["betting.vig_removal"]
    changed = 0
    for bet in conn.execute(_OPEN_BETS_SQL).fetchall():
        result = markets.grade(bet["market"], bet["side"], bet["line"], bet["home_score"], bet["away_score"])
        closing_pairs = lines.pairs(lines.closing_quotes(conn, bet["game_id"]))
        close = clv.closing(bet["market"], bet["side"], bet["line"], closing_pairs, vig_removal)
        value = None if close is None else clv.closing_line_value(bet["price"], close.probability)
        conn.execute(
            "UPDATE bets SET result = ?, closing_price = ?, clv = ? WHERE bet_id = ?",
            (result, None if close is None else close.price, value, bet["bet_id"]),
        )
        changed += 1
    return changed


def ledger(conn: sqlite3.Connection) -> Ledger:
    """Totals over settled bets: stakes, profit, and mean CLV where it is known."""
    rows = conn.execute(_SETTLED_SQL).fetchall()
    profit = sum(_profit(row["stake"], row["price"], row["result"]) for row in rows)
    values = [row["clv"] for row in rows if row["clv"] is not None]
    return Ledger(
        bets=len(rows),
        staked=sum(row["stake"] for row in rows),
        profit=profit,
        with_clv=len(values),
        mean_clv=sum(values) / len(values) if values else None,
    )


def _profit(stake: float, price: int, result: str) -> float:
    if result == "win":
        return stake * (decimal_odds(price) - 1)
    return -stake if result == "loss" else 0.0
