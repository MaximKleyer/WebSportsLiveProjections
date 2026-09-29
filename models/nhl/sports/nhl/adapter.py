"""NhlAdapter: the SportAdapter implementation for the NHL.

Reads that feed a prediction go through core.data.snapshots (rule 1) and exclude the predicted
game's own day (rule 2). Ratings are refit per snapshot and cached; a season's prior comes from
the previous season's final ratings; game-model parameters for a season are fit on every earlier
season's games, using the means that were predicted for them on their own game days.
"""

import sqlite3
from datetime import datetime
from typing import Any

import pandas as pd

from core.config import Config
from core.data import db
from core.data.snapshots import Snapshot
from core.game_model.score_dist import ScoreDist
from core.ratings.poisson_ratings import Prior, Ratings, RatingsConfig, fit_ratings
from core.ratings.priors import opening_prior, season_prior
from core.season.standings import PlayoffSpec, StandingsRules
from sports.base import SportAdapter
from sports.nhl import game_model
from sports.nhl.game_model import GameParams, GameRecord, fit_game_params

PLAYOFFS = 3

# One row per team per completed game: regulation goals excluding empty-net goals, and 5v5 xG.
_OBSERVATIONS_SQL = """
WITH done AS (
    SELECT game_id, date, start_ts, home_id, away_id FROM games
    WHERE season = :season AND home_score IS NOT NULL AND date < :before_date AND start_ts < :as_of
), regulation AS (
    SELECT s.game_id, s.team_id, count(*) AS goals
    FROM done CROSS JOIN shots s ON s.game_id = done.game_id
    WHERE s.event_type = 'goal' AND s.period <= :regulation_periods AND s.empty_net = 0
    GROUP BY s.game_id, s.team_id
)
SELECT d.game_id, d.date, d.start_ts, t.team_id AS attacker,
       CASE WHEN t.team_id = d.home_id THEN d.away_id ELSE d.home_id END AS defender,
       t.team_id = d.home_id AS is_home, coalesce(r.goals, 0) AS goals, t.xg_5v5 AS xg
FROM done d JOIN team_game_stats t ON t.game_id = d.game_id
LEFT JOIN regulation r ON r.game_id = t.game_id AND r.team_id = t.team_id
ORDER BY d.start_ts, d.game_id, t.team_id
"""

# Every completed game of earlier seasons, with regulation goals split into empty-net and other.
_OUTCOMES_SQL = """
WITH done AS (
    SELECT game_id, season, date, start_ts, game_type, home_id, away_id, home_score, away_score, end_type
    FROM games
    WHERE season < :season AND home_score IS NOT NULL AND date < :before_date AND start_ts < :as_of
), goals AS (
    SELECT s.game_id, s.team_id, sum(s.empty_net = 0) AS goals, sum(s.empty_net = 1) AS empty_net
    FROM done CROSS JOIN shots s ON s.game_id = done.game_id
    WHERE s.event_type = 'goal' AND s.period <= :regulation_periods
    GROUP BY s.game_id, s.team_id
)
SELECT d.*, coalesce(h.goals, 0) AS home_goals, coalesce(h.empty_net, 0) AS home_empty_net,
       coalesce(a.goals, 0) AS away_goals, coalesce(a.empty_net, 0) AS away_empty_net
FROM done d
LEFT JOIN goals h ON h.game_id = d.game_id AND h.team_id = d.home_id
LEFT JOIN goals a ON a.game_id = d.game_id AND a.team_id = d.away_id
ORDER BY d.start_ts, d.game_id
"""


class NhlAdapter(SportAdapter):
    def __init__(self, conn: sqlite3.Connection, config: Config) -> None:
        self.conn = conn
        self.config = config
        self.ratings_config = RatingsConfig(
            half_life_games=config["ratings.half_life_games"],
            xg_weight=config["ratings.xg_weight"],
            prior_games=config["ratings.prior_games"],
            tolerance=config["ratings.solver_tolerance"],
            max_iterations=config["ratings.solver_max_iterations"],
        )
        self.lead_minutes = config["backtest.as_of_lead_minutes"]
        self.max_goals = config["score_model.max_goals"]
        self.regulation_periods = config["score_model.regulation_periods"]
        self.empty_net_leads = tuple(config["score_model.empty_net_leads"])
        opening = dict(config["score_model.opening_params"])
        self.opening_params = GameParams(**{**opening, "empty_net": tuple(opening["empty_net"])})
        if len(self.opening_params.empty_net) != len(self.empty_net_leads):
            raise ValueError("score_model.opening_params.empty_net needs one rate per empty_net_leads entry")
        self._ratings: dict[tuple[int, Snapshot], Ratings] = {}
        self._latest: dict[int, Ratings] = {}  # per season: warm start for the next fit
        self._final: dict[int, Ratings] = {}
        self._params: dict[int, GameParams] = {}
        self._means: dict[int, tuple[float, float]] = {}

    # --- SportAdapter ---------------------------------------------------------------------------

    def load_games(self, season: int) -> pd.DataFrame:
        return db.frame(self.conn, "SELECT * FROM games WHERE season = :season ORDER BY start_ts, game_id", {"season": season})

    def build_features(self, game_id: int, as_of: datetime) -> dict[str, Any]:
        game = self._game(game_id)
        lam_home, lam_away = self._expected_goals(game, self._snapshot_for(game, db.format_ts(as_of)))
        return {"lambda_home": lam_home, "lambda_away": lam_away, "playoff": game["game_type"] == PLAYOFFS}

    def team_ratings(self, as_of: datetime) -> pd.DataFrame:
        """Ratings for the season of the next game after `as_of`, from earlier days' games."""
        stamp = db.format_ts(as_of)
        upcoming = self.conn.execute(
            "SELECT season, date FROM games WHERE start_ts > ? ORDER BY start_ts LIMIT 1", (stamp,)
        ).fetchone()
        if upcoming is None:
            raise ValueError(f"no game after {stamp}")
        return self._season_ratings(upcoming["season"], Snapshot(stamp, upcoming["date"])).frame()

    def score_distribution(self, game_id: int, as_of: datetime) -> ScoreDist:
        game = self._game(game_id)
        snapshot = self._snapshot_for(game, db.format_ts(as_of))
        lam_home, lam_away = self._expected_goals(game, snapshot)
        return game_model.score_distribution(
            lam_home,
            lam_away,
            self._game_params(game["season"]),
            playoff=game["game_type"] == PLAYOFFS,
            max_goals=self.max_goals,
            empty_net_leads=self.empty_net_leads,
        )

    def standings_rules(self) -> StandingsRules:
        return StandingsRules(self.config["standings.points_win"], self.config["standings.points_otl"])

    def playoff_format(self) -> PlayoffSpec:
        return PlayoffSpec(self.config["playoffs.division_qualifiers"], self.config["playoffs.wildcards_per_conference"])

    # --- Snapshots and games --------------------------------------------------------------------

    def day_snapshot(self, date: str) -> Snapshot:
        """The standard snapshot for predicting `date`'s games."""
        return Snapshot.before_first_game(self.conn, date, self.lead_minutes)

    def _game(self, game_id: int) -> sqlite3.Row:
        game = self.conn.execute("SELECT * FROM games WHERE game_id = ?", (game_id,)).fetchone()
        if game is None:
            raise KeyError(f"unknown game {game_id}")
        return game

    def _snapshot_for(self, game: sqlite3.Row, as_of: str) -> Snapshot:
        if as_of >= game["start_ts"]:
            raise ValueError(f"as_of {as_of} is not before game {game['game_id']} starts ({game['start_ts']})")
        return Snapshot(as_of, game["date"])

    def _teams(self, season: int) -> tuple[int, ...]:
        rows = self.conn.execute(
            "SELECT home_id FROM games WHERE season = ? UNION SELECT away_id FROM games WHERE season = ?", (season, season)
        )
        return tuple(sorted(row[0] for row in rows))

    def _seasons_before(self, season: int) -> list[int]:
        return [row[0] for row in self.conn.execute("SELECT DISTINCT season FROM games WHERE season < ? ORDER BY season", (season,))]

    def _season_start(self, season: int) -> Snapshot:
        """Everything knowable before the season's first game: all earlier seasons, nothing of this one."""
        first = self.conn.execute(
            "SELECT date, start_ts FROM games WHERE season = ? ORDER BY start_ts LIMIT 1", (season,)
        ).fetchone()
        return Snapshot(first["start_ts"], first["date"])

    # --- Ratings --------------------------------------------------------------------------------

    def _expected_goals(self, game: sqlite3.Row, snapshot: Snapshot) -> tuple[float, float]:
        ratings = self._season_ratings(game["season"], snapshot)
        return ratings.expected_goals(game["home_id"], game["away_id"])

    def _season_ratings(self, season: int, snapshot: Snapshot) -> Ratings:
        key = (season, snapshot)
        if key not in self._ratings:
            teams = self._teams(season)
            observations = self._observations(season, snapshot, len(teams))
            games_played = observations["game_id"].nunique()
            ratings = fit_ratings(
                observations,
                teams,
                self._prior(season),
                2 * games_played / len(teams),
                self.ratings_config,
                start=self._latest.get(season),
            )
            self._ratings[key] = self._latest[season] = ratings
        return self._ratings[key]

    def _observations(self, season: int, snapshot: Snapshot, n_teams: int) -> pd.DataFrame:
        rows = snapshot.read(
            self.conn, _OBSERVATIONS_SQL, season=season, regulation_periods=self.regulation_periods
        )
        games_per_date = rows.groupby("date")["game_id"].nunique().sort_index()
        games_after = games_per_date[::-1].cumsum()[::-1] - games_per_date  # games on later dates
        rows["age_games"] = rows["date"].map(2 * games_after / n_teams).astype(float)
        rows["xg"] = pd.to_numeric(rows["xg"], errors="coerce")
        return rows

    def _prior(self, season: int) -> Prior:
        earlier = self._seasons_before(season)
        if not earlier:
            return opening_prior(self.config["ratings.opening_goals_per_game"], self.config["ratings.opening_home_advantage"])
        predecessors = {int(team): int(source) for team, source in self.config["ratings.predecessors"].items()}
        return season_prior(
            self._final_ratings(earlier[-1], season),
            self._teams(season),
            self.config["ratings.prior_regression"],
            predecessors,
        )

    def _final_ratings(self, season: int, following: int) -> Ratings:
        """`season`'s ratings after its last game, as known before `following` opens."""
        if season not in self._final:
            self._final[season] = self._season_ratings(season, self._season_start(following))
        return self._final[season]

    # --- Game model -----------------------------------------------------------------------------

    def _game_params(self, season: int) -> GameParams:
        if season not in self._params:
            if not self._seasons_before(season):
                self._params[season] = self.opening_params
            else:
                records = self._records_before(season)
                self._params[season] = fit_game_params(records, self.empty_net_leads)
        return self._params[season]

    def _records_before(self, season: int) -> list[GameRecord]:
        """Every earlier-season game with the means predicted for it on its own game day."""
        outcomes = self._season_start(season).read(
            self.conn, _OUTCOMES_SQL, season=season, regulation_periods=self.regulation_periods
        )
        records = []
        for game in outcomes.itertuples(index=False):
            lam_home, lam_away = self.day_means(game.game_id, game.date)
            records.append(GameRecord(
                lam_home, lam_away, int(game.home_goals), int(game.away_goals), int(game.home_empty_net),
                int(game.away_empty_net), game.end_type, game.home_score > game.away_score, game.game_type == PLAYOFFS,
            ))
        return records

    def day_means(self, game_id: int, date: str) -> tuple[float, float]:
        """The game's (home, away) means as predicted on its own game day (the standard snapshot)."""
        if game_id not in self._means:
            game = self._game(game_id)
            self._means[game_id] = self._expected_goals(game, self.day_snapshot(date))
        return self._means[game_id]
