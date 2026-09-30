"""Flagging and settling bets end to end on the synthetic league, with lines written for the test."""

import sqlite3

import pytest

from core.betting import lines
from core.betting.lines import MarketLine
from core.betting.odds import american_odds, decimal_odds
from core.game_model import derived
from core.game_model.score_dist import ScoreDist
from pipelines import backtest_run, bets_run
from test_nhl_adapter import CONFIG, SEASONS, late_game, seed_league

VERSION = "abc1234+cafe0000"


def prices(probability: float, margin: float = 0.045) -> tuple[int, int]:
    """American prices of a two-sided market whose fair odds are `probability`, with a bookmaker's margin."""
    return tuple(american_odds(1 / (p * (1 + margin))) for p in (probability, 1 - probability))


@pytest.fixture
def league(conn: sqlite3.Connection) -> tuple[sqlite3.Connection, sqlite3.Row, sqlite3.Row]:
    """A stored backtest, and one game with lines that undersell its home team by five points."""
    seed_league(conn)
    backtest_run.store(conn, backtest_run.walk(conn, CONFIG, list(SEASONS)), VERSION)
    game = late_game(conn, SEASONS[1], 25)
    prediction = conn.execute("SELECT * FROM predictions WHERE game_id = ?", (game["game_id"],)).fetchone()
    model = derived.p_home_win(ScoreDist.from_bytes(prediction["dist_blob"]))
    home, away = prices(model - 0.05)
    late_home, late_away = prices(model + 0.10)
    close_home, close_away = prices(model - 0.02)
    day = game["date"]
    lines.store(conn, [
        MarketLine(game["game_id"], "book", "ml", "home", None, home, f"{day}T12:00:00Z"),
        MarketLine(game["game_id"], "book", "ml", "away", None, away, f"{day}T12:00:00Z"),
        # Moved after the prediction was made: a price the model could not have seen.
        MarketLine(game["game_id"], "book", "ml", "home", None, late_home, f"{day}T20:00:00Z"),
        MarketLine(game["game_id"], "book", "ml", "away", None, late_away, f"{day}T20:00:00Z"),
        MarketLine(game["game_id"], "book", "ml", "home", None, close_home, f"{day}T22:50:00Z"),
        MarketLine(game["game_id"], "book", "ml", "away", None, close_away, f"{day}T22:50:00Z"),
    ])
    return conn, game, prediction


def test_a_bet_is_flagged_from_the_lines_known_when_the_prediction_was_made(league) -> None:
    conn, game, prediction = league
    assert prediction["as_of"] < f"{game['date']}T20:00:00Z"
    result = bets_run.flag(conn, CONFIG, [game["game_id"]], VERSION)
    assert [(bet.candidate.quote.market, bet.candidate.quote.side) for bet in result.flagged] == [("ml", "home")]
    bet = result.flagged[0]
    assert bet.candidate.quote.snapshot_ts == f"{game['date']}T12:00:00Z"  # not the later, shorter price
    assert bet.candidate.edge == pytest.approx(0.05, abs=0.01)
    assert bet.stake == pytest.approx(bet.candidate.stake_fraction * CONFIG["betting.bankroll"])
    assert 0 < bet.stake <= CONFIG["betting.max_stake_fraction"]
    row = conn.execute("SELECT * FROM bets").fetchone()
    assert (row["pred_id"], row["market"], row["side"], row["line"], row["price"]) == (
        prediction["pred_id"], "ml", "home", None, bet.candidate.quote.price_american)
    assert row["result"] is None and row["clv"] is None


def test_a_game_is_bet_on_once(league) -> None:
    conn, game, prediction = league
    bets_run.flag(conn, CONFIG, [game["game_id"]], VERSION)
    again = bets_run.flag(conn, CONFIG, [game["game_id"]], VERSION)
    assert again.flagged == [] and again.skipped == {game["game_id"]: "already bet on"}
    # Predicted again later (as `nhl daily` may): still no second helping of bets on the game.
    conn.execute("INSERT INTO predictions (game_id, model_version, created_ts, as_of, p_home_win, dist_blob)"
                 " VALUES (?, ?, ?, ?, ?, ?)", (game["game_id"], VERSION, f"{game['date']}T21:00:00Z",
                                                f"{game['date']}T21:00:00Z", prediction["p_home_win"], prediction["dist_blob"]))
    later = bets_run.flag(conn, CONFIG, [game["game_id"]], VERSION)
    assert later.flagged == [] and later.skipped == {game["game_id"]: "already bet on"}
    assert conn.execute("SELECT count(*) FROM bets").fetchone()[0] == 1


def test_games_without_a_prediction_or_lines_are_skipped(league) -> None:
    conn, game, _ = league
    other = late_game(conn, SEASONS[1], 26)
    result = bets_run.flag(conn, CONFIG, [other["game_id"]], VERSION)
    assert result.skipped == {other["game_id"]: "no lines known before the prediction"}
    unknown = bets_run.flag(conn, CONFIG, [game["game_id"]], "another+version")
    assert unknown.skipped == {game["game_id"]: "no prediction stored under another+version"}


def test_settling_grades_the_bet_and_records_clv_against_the_close(league) -> None:
    conn, game, _ = league
    bets_run.flag(conn, CONFIG, [game["game_id"]], VERSION)
    assert bets_run.settle(conn, CONFIG) == 1
    row = conn.execute("SELECT * FROM bets").fetchone()
    assert row["result"] == ("win" if game["home_score"] > game["away_score"] else "loss")
    assert row["clv"] is None  # the closing quote is not marked yet

    assert lines.mark_closing(conn, now="2030-01-01T00:00:00Z") == 2
    assert bets_run.settle(conn, CONFIG) == 1
    row = conn.execute("SELECT * FROM bets").fetchone()
    close_home, close_away = (
        conn.execute("SELECT price_american FROM market_lines WHERE is_closing = 1 AND side = ?", (side,)).fetchone()[0]
        for side in ("home", "away")
    )
    implied = [1 / decimal_odds(price) for price in (close_home, close_away)]
    closing_probability = implied[0] / sum(implied)
    assert row["closing_price"] == close_home
    assert row["clv"] == pytest.approx(closing_probability * decimal_odds(row["price"]) - 1)
    assert row["clv"] > 0  # the price taken beat the close
    assert bets_run.settle(conn, CONFIG) == 0  # nothing left open


def test_the_ledger_adds_up_settled_bets(league) -> None:
    conn, game, _ = league
    bets_run.flag(conn, CONFIG, [game["game_id"]], VERSION)
    lines.mark_closing(conn, now="2030-01-01T00:00:00Z")
    bets_run.settle(conn, CONFIG)
    row = conn.execute("SELECT * FROM bets").fetchone()
    ledger = bets_run.ledger(conn)
    won = row["result"] == "win"
    assert (ledger.bets, ledger.with_clv) == (1, 1)
    assert ledger.staked == pytest.approx(row["stake"])
    assert ledger.profit == pytest.approx(row["stake"] * (decimal_odds(row["price"]) - 1) if won else -row["stake"])
    assert ledger.mean_clv == pytest.approx(row["clv"])


def test_stored_backtest_predictions_carry_the_home_puck_line(league) -> None:
    conn, _, prediction = league
    dist = ScoreDist.from_bytes(prediction["dist_blob"])
    assert prediction["p_home_pl"] == pytest.approx(derived.market_outcome(dist, "puckline", "home", -1.5).win)
    assert prediction["p_over"] is None and prediction["total_line"] is None
