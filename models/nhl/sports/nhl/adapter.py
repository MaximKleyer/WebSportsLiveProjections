"""NhlAdapter: the SportAdapter implementation for the NHL.

A game's scoring means start from the team ratings and are multiplied by a fitted adjustment for
the goalie in the opposing net (sports.nhl.goalies) and each team's situation
(sports.nhl.features). They drive the score distribution (sports.nhl.game_model), whose moneyline
is Platt-scaled.

Reads that feed a prediction go through core.data.snapshots (rule 1) and exclude the predicted
game's own day (rule 2). The one exception is a backtest's actual starting goalie: see
`_actual_starter`. Everything that is fit is fit on the past: ratings per snapshot, a season's
prior from the previous season's final ratings, and a season's adjustment coefficients,
game-model parameters and win calibration on earlier seasons' games, using what was predicted
for those games on their own game days.

A game at a neutral site (the Global Series) has no home ice, in the ratings fit and in its
prediction. `season_inputs` hands the season simulator a season as known at a snapshot.
"""

import math
import sqlite3
from collections import Counter
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from core.config import Config
from core.data import db
from core.data.fit_cache import FitCache
from core.data.snapshots import Snapshot
from core.eval.calibration import PlattScaling, fit_platt
from core.game_model import derived
from core.game_model.adjustments import RateAdjustment, fit_rate_adjustment, prior_adjustment
from core.game_model.score_dist import ScoreDist
from core.ratings.poisson_ratings import (
    Prior,
    Ratings,
    RatingsConfig,
    RatingsPosterior,
    decay,
    fit_ratings,
    games_since,
    goals_share,
    ratings_posterior,
)
from core.ratings.priors import opening_prior, season_prior
from core.season.simulate import GameModel, SeasonInputs
from core.season.standings import UNPLAYED, League, PlayoffSpec, Schedule, Standings, StandingsRules
from sports.base import SportAdapter
from sports.nhl import game_model, goalies, tiebreakers
from sports.nhl.features import (
    AWAY_ATTACKING,
    GOALIE_TERM,
    HOME_ATTACKING,
    NO_TERMS,
    SITUATION_TERMS,
    TERMS,
    coefficient_priors,
    situation_terms,
    team_situation,
)
from sports.nhl.game_model import GameParams, GameRecord, fit_game_params
from sports.nhl.goalies import GoalieRatings, TeamGoaltending

REGULAR_SEASON, PLAYOFFS = 2, 3
# Config sections no season-level fit reads: changing them keeps the fits kept on disk.
_NOT_FIT_SETTINGS = ("paths", "ingest", "odds_api", "betting", "daily", "power_rankings")
ACTUAL = "actual"  # a starter known only at puck drop: the backtest's flagged leak
LIKELY = "likely"  # no starter on record: the team's likeliest goalies, weighed by their chances
SIDES = (HOME_ATTACKING, AWAY_ATTACKING)  # pairs below are (home, away)

# One row per team per completed game: regulation goals excluding empty-net goals, 5v5 xG, and
# the venue's clock relative to Eastern time. Nobody is at home at a neutral site.
_OBSERVATIONS_SQL = """
WITH done AS (
    SELECT g.game_id, g.date, g.start_ts, g.home_id, g.away_id,
           v.utc_offset_min - v.eastern_utc_offset_min AS zone_min, coalesce(v.neutral_site, 0) AS neutral_site
    FROM games g LEFT JOIN game_venues v ON v.game_id = g.game_id
    WHERE g.season = :season AND g.home_score IS NOT NULL AND g.date < :before_date AND g.start_ts < :as_of
), regulation AS (
    SELECT s.game_id, s.team_id, count(*) AS goals
    FROM done CROSS JOIN shots s ON s.game_id = done.game_id
    WHERE s.event_type = 'goal' AND s.period <= :regulation_periods AND s.empty_net = 0
    GROUP BY s.game_id, s.team_id
)
SELECT d.game_id, d.date, d.start_ts, d.zone_min, t.team_id AS attacker,
       CASE WHEN t.team_id = d.home_id THEN d.away_id ELSE d.home_id END AS defender,
       t.team_id = d.home_id AND d.neutral_site = 0 AS is_home, coalesce(r.goals, 0) AS goals, t.xg_5v5 AS xg
FROM done d JOIN team_game_stats t ON t.game_id = d.game_id
LEFT JOIN regulation r ON r.game_id = t.game_id AND r.team_id = t.team_id
ORDER BY d.start_ts, d.game_id, t.team_id
"""

# A season's regular-season fixtures, known in advance; results only for games inside the snapshot.
# `forfeit`: the game was won in overtime by a goal into an empty net. NHL Rule 84: a club that
# pulls its goalie in overtime and concedes into the empty net forfeits its point for the
# overtime loss (the league's own standings and game summaries score Minnesota's 1-2 loss to Vegas
# on 2024-03-30, game 2023021166, as a regulation loss worth nothing). The rule spares a goalie
# pulled for a delayed penalty, which the data cannot tell apart: that takes an own goal into the
# empty net, and none of 2021-26 needed it.
_FIXTURES_SQL = """
SELECT g.game_id, g.date, g.start_ts, g.home_id, g.away_id,
       CASE WHEN g.date < :before_date AND g.start_ts < :as_of THEN g.home_score END AS home_score,
       CASE WHEN g.date < :before_date AND g.start_ts < :as_of THEN g.away_score END AS away_score,
       CASE WHEN g.date < :before_date AND g.start_ts < :as_of THEN g.end_type END AS end_type,
       CASE WHEN g.date < :before_date AND g.start_ts < :as_of THEN
           g.end_type = 'OT' AND EXISTS (
               SELECT 1 FROM shots s WHERE s.game_id = g.game_id AND s.event_type = 'goal'
                 AND s.period > :regulation_periods AND s.empty_net = 1)
       END AS forfeit,
       coalesce(v.neutral_site, 0) AS neutral_site, v.utc_offset_min - v.eastern_utc_offset_min AS zone_min
FROM games g LEFT JOIN game_venues v ON v.game_id = g.game_id
WHERE g.season = :season AND g.game_type = :game_type
ORDER BY g.start_ts, g.game_id
"""
_FIXTURE_OUTCOMES = ("home_score", "away_score", "end_type", "forfeit")

_PLAYOFF_RESULTS_SQL = """
SELECT game_id, date, start_ts, home_id, away_id, home_score, away_score FROM games
WHERE season = :season AND game_type = :game_type AND home_score IS NOT NULL
  AND date < :before_date AND start_ts < :as_of
ORDER BY start_ts, game_id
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

# One row per goalie per completed game (goalies.APPEARANCE_COLUMNS), for the games inside this
# snapshot but outside the one already held (:have_before_date, :have_as_of).
_APPEARANCES_SQL = """
WITH done AS (
    SELECT game_id, season, date, start_ts, home_id, away_id FROM games
    WHERE home_score IS NOT NULL AND date < :before_date AND start_ts < :as_of
      AND NOT (date < :have_before_date AND start_ts < :have_as_of)
)
SELECT d.game_id, d.season, d.date, d.start_ts,
       CASE WHEN s.team_id = d.home_id THEN d.away_id ELSE d.home_id END AS team_id, s.goalie_id,
       sum(s.event_type <> 'missed-shot') AS shots,
       sum(s.xg IS NOT NULL AND s.event_type <> 'missed-shot') AS rated_shots,
       total(s.xg) AS xg,
       sum(s.xg IS NOT NULL AND s.event_type = 'goal') AS goals
FROM done d CROSS JOIN shots s ON s.game_id = d.game_id
WHERE s.goalie_id IS NOT NULL
GROUP BY d.game_id, team_id, s.goalie_id
ORDER BY d.start_ts, d.game_id, s.goalie_id
"""

# Every back-to-back of earlier seasons: did the goalie who started the first game start the second?
_REPEAT_STARTS_SQL = """
WITH starts AS (
    SELECT g.game_id, g.date, g.start_ts, s.team_id, s.goalie_id
    FROM games g JOIN goalie_starts s ON s.game_id = g.game_id AND s.status = 'actual'
    WHERE g.season < :season AND g.date < :before_date AND g.start_ts < :as_of
)
SELECT later.game_id, later.date, later.start_ts, later.goalie_id = earlier.goalie_id AS same
FROM starts later JOIN starts earlier ON earlier.team_id = later.team_id AND earlier.date = date(later.date, '-1 day')
"""

# Each team's latest goalie list known before the snapshot (goalie_rosters, fetched by `nhl daily`).
_ROSTERS_SQL = """
SELECT r.team_id, r.goalie_id, r.snapshot_ts FROM goalie_rosters r
JOIN (SELECT team_id, max(snapshot_ts) AS latest FROM goalie_rosters WHERE snapshot_ts < :as_of GROUP BY team_id) l
  ON l.team_id = r.team_id AND l.latest = r.snapshot_ts
ORDER BY r.team_id, r.goalie_id
"""

_PREGAME_STARTERS_SQL = """
SELECT team_id, goalie_id, status, snapshot_ts FROM goalie_starts
WHERE game_id = :game_id AND status IN ('projected', 'confirmed') AND snapshot_ts < :as_of
ORDER BY snapshot_ts
"""


@dataclass(frozen=True)
class GoalieSettings:
    enabled: bool
    prior_shots: float
    use_actual_starters: bool
    coefficient_prior_sd: float
    likely_starters: int  # an unknown starter: the team's this many likeliest goalies; 0 for its recent mix


@dataclass(frozen=True)
class SituationalSettings:
    enabled: bool
    rest_cap_days: int
    travel_cap_hours: float
    coefficient_prior_sd: float


@dataclass(frozen=True)
class SeasonState:
    """A season as of a snapshot: its ratings, and where and when each team last played."""

    ratings: Ratings
    games_played: int
    last_game: Mapping[int, tuple[str, float | None]]  # team -> (date, venue zone: minutes from Eastern time)


@dataclass(frozen=True)
class GoalieState:
    ratings: GoalieRatings
    teams: Mapping[int, TeamGoaltending]
    start_odds: Mapping[int, Mapping[int, float]]  # team -> goalie -> usual share of its starts


StarterOdds = tuple[tuple[int, float], ...]  # (goalie, P(he starts)), likeliest first; empty when nothing is known


@dataclass(frozen=True)
class GameInputs:
    """What one game's means are built from, as of a snapshot. Pairs are (home, away)."""

    base: tuple[float, float]  # the ratings' means
    starters: tuple[int | None, int | None]  # the likeliest starter
    starter_sources: tuple[str | None, str | None]  # 'confirmed', 'projected', 'actual' (a leak) or 'likely'
    terms: tuple[tuple[float, ...], tuple[float, ...]]  # features.TERMS for each team's scoring
    starter_odds: tuple[StarterOdds, StarterOdds] = ((), ())


@dataclass
class _RatingsStore:
    states: dict[tuple[int, Snapshot], SeasonState] = field(default_factory=dict)
    latest: dict[int, Ratings] = field(default_factory=dict)  # per season: warm start for the next fit


class RatingsCache:
    """Ratings fits shared between adapters on the same database whose ratings settings match.

    A backtest of the model and of a baseline that differs only after the ratings (no goalie
    adjustment, say) then fits the ratings once.
    """

    def __init__(self) -> None:
        self._stores: dict[Hashable, _RatingsStore] = {}

    def store(self, settings: Hashable) -> _RatingsStore:
        return self._stores.setdefault(settings, _RatingsStore())


class NhlAdapter(SportAdapter):
    def __init__(self, conn: sqlite3.Connection, config: Config, ratings_cache: RatingsCache | None = None) -> None:
        self.conn = conn
        self.config = config
        self.ratings_config = RatingsConfig(
            half_life_games=config["ratings.half_life_games"],
            xg_weight=config["ratings.xg_weight"],
            prior_games=config["ratings.prior_games"],
            tolerance=config["ratings.solver_tolerance"],
            max_iterations=config["ratings.solver_max_iterations"],
        )
        self.prior_regression = config["ratings.prior_regression"]
        self.predecessors = {int(team): int(source) for team, source in config["ratings.predecessors"].items()}
        self.opening = (config["ratings.opening_goals_per_game"], config["ratings.opening_home_advantage"])
        self.goalie = GoalieSettings(
            enabled=config["goalie.enabled"],
            prior_shots=config["goalie.gsax_prior_shots"],
            use_actual_starters=config["goalie.use_actual_starters"],
            coefficient_prior_sd=config["goalie.coefficient_prior_sd"],
            likely_starters=config["goalie.likely_starters"],
        )
        self.situational = SituationalSettings(
            enabled=config["situational.enabled"],
            rest_cap_days=config["situational.rest_cap_days"],
            travel_cap_hours=config["situational.travel_cap_hours"],
            coefficient_prior_sd=config["situational.coefficient_prior_sd"],
        )
        self.coefficient_priors = coefficient_priors(
            self.situational.coefficient_prior_sd, self.goalie.coefficient_prior_sd
        )
        self.calibrate = config["calibration.enabled"]
        self.calibration_seasons = _season_window(config["calibration.train_seasons"])
        self.lead_minutes = config["backtest.as_of_lead_minutes"]
        self.max_goals = config["score_model.max_goals"]
        self.regulation_periods = config["score_model.regulation_periods"]
        self.empty_net_leads = tuple(config["score_model.empty_net_leads"])
        opening = dict(config["score_model.opening_params"])
        self.opening_params = GameParams(**{**opening, "empty_net": tuple(opening["empty_net"]),
                                            "empty_net_twice": tuple(opening["empty_net_twice"])})
        for name in ("empty_net", "empty_net_twice"):
            if len(getattr(self.opening_params, name)) != len(self.empty_net_leads):
                raise ValueError(f"score_model.opening_params.{name} needs one rate per empty_net_leads entry")
        store = (ratings_cache or RatingsCache()).store((
            self.ratings_config, self.prior_regression, tuple(sorted(self.predecessors.items())), self.opening,
            self.regulation_periods,
        ))
        self._states = store.states
        self._latest = store.latest
        self._games: dict[int, sqlite3.Row] = {}
        self._venues: dict[int, tuple[float | None, bool]] = {}
        self._day_snapshots: dict[str, Snapshot] = {}
        self._inputs: dict[tuple[int, Snapshot], GameInputs] = {}
        self._day_win: dict[int, float] = {}  # uncalibrated home win probability as of the game's own day
        self._outcomes: dict[int, pd.DataFrame] = {}
        # Season-level fits, kept on disk between runs too (core.data.fit_cache)
        self.fits = FitCache(conn, {name: value for name, value in config.values.items() if name not in _NOT_FIT_SETTINGS})
        self._adjustments: dict[int, RateAdjustment] = {}
        self._params: dict[int, GameParams] = {}
        self._calibrations: dict[int, PlattScaling] = {}
        self._appearances: tuple[Snapshot, pd.DataFrame] | None = None  # the latest cumulative read
        self._goalie_states: dict[tuple[int, Snapshot], GoalieState] = {}
        self._final_shares: dict[int, pd.DataFrame] = {}
        self._played_yesterday: dict[Snapshot, frozenset[int]] = {}
        self._yesterday_starters: dict[Snapshot, dict[int, int]] = {}
        self._repeat_rates: dict[int, float | None] = {}
        self._roster_reads: dict[Snapshot, dict[int, list[int]]] = {}

    # --- SportAdapter ---------------------------------------------------------------------------

    def load_games(self, season: int) -> pd.DataFrame:
        return db.frame(self.conn, "SELECT * FROM games WHERE season = :season ORDER BY start_ts, game_id", {"season": season})

    def build_features(self, game_id: int, as_of: datetime) -> dict[str, Any]:
        game = self._game(game_id)
        inputs = self._game_inputs(game, self._snapshot_for(game, db.format_ts(as_of)))
        lam_home, lam_away = self._means(game["season"], inputs)
        return {
            "lambda_home": lam_home,
            "lambda_away": lam_away,
            "ratings_lambda_home": inputs.base[0],
            "ratings_lambda_away": inputs.base[1],
            "home_starter": inputs.starters[0],
            "away_starter": inputs.starters[1],
            "home_starter_source": inputs.starter_sources[0],
            "away_starter_source": inputs.starter_sources[1],
            "home_starter_odds": inputs.starter_odds[0],
            "away_starter_odds": inputs.starter_odds[1],
            "playoff": game["game_type"] == PLAYOFFS,
        }

    def team_ratings(self, as_of: datetime) -> pd.DataFrame:
        """Ratings for the season of the next game after `as_of`, from earlier days' games."""
        stamp = db.format_ts(as_of)
        upcoming = self.conn.execute(
            "SELECT season, date FROM games WHERE start_ts > ? ORDER BY start_ts LIMIT 1", (stamp,)
        ).fetchone()
        if upcoming is None:
            raise ValueError(f"no game after {stamp}")
        return self._season_state(upcoming["season"], Snapshot(stamp, upcoming["date"])).ratings.frame()

    def team_strengths(self, season: int, snapshot: Snapshot) -> pd.DataFrame:
        """How the model rates each team at `snapshot`, against a league-average opponent at a
        neutral site, in log goals, higher better:

          * offense: its scoring;
          * defense: what it allows, less the goaltending its rating has absorbed;
          * goalies: what its likeliest starters save, at the fitted goalie coefficient.

        They add up to `net`: they are its scoring and conceding rates before a game's situation
        moves them (sports.nhl.goalies explains the absorbed part). Also its means against that
        opponent (`goals_for`, `goals_against`: regulation goals before empty-net goals) and the
        chance it beats it (`p_win`, from the score model, averaged over who is listed at home).
        """
        state = self._season_state(season, snapshot)
        ratings = state.ratings
        offense = np.array(ratings.offense, dtype=float)
        defense = np.array(ratings.defense, dtype=float)
        goaltending = np.zeros(len(ratings.teams))
        goalie_state = self._goalie_state(season, snapshot, state) if self.goalie.enabled else None
        if goalie_state is not None and goalie_state.ratings.goals_per_shot > 0:
            per_shot = goalie_state.ratings.goals_per_shot
            weight = -self._adjustment(season).coefficients[TERMS.index(GOALIE_TERM)]  # saves remove goals
            for index, team in enumerate(ratings.teams):
                held = goalie_state.teams.get(team, TeamGoaltending(0.0, 0.0))
                starters = (goalies.likely_starters(self._usual_shares(season, snapshot, state, team), None, None,
                                                    self.goalie.likely_starters) if self.goalie.likely_starters > 0 else ())
                rating = sum(chance * goalie_state.ratings.of(goalie) for goalie, chance in starters) if starters \
                    else held.expected
                defense[index] -= weight * held.absorbed / per_shot
                goaltending[index] = weight * rating / per_shot
        goals_for = np.exp(ratings.intercept + offense)
        goals_against = np.exp(ratings.intercept - defense - goaltending)
        return pd.DataFrame({
            "team_id": ratings.teams, "offense": offense, "defense": defense, "goalies": goaltending,
            "net": offense + defense + goaltending, "goals_for": goals_for, "goals_against": goals_against,
            "p_win": [self._neutral_win(season, scored, conceded) for scored, conceded in zip(goals_for, goals_against)],
        })

    def _neutral_win(self, season: int, scoring: float, conceding: float) -> float:
        """P(a team with these regulation means beats its opponent), averaged over which is listed
        at home so that neither the overtime split nor the calibration favours it."""
        params, calibration = self._game_params(season), self._calibration(season)

        def first_wins(home: float, away: float) -> float:
            return derived.p_home_win(game_model.score_distribution(
                home, away, params, playoff=False, max_goals=self.max_goals, empty_net_leads=self.empty_net_leads,
                calibration=calibration))

        return (first_wins(scoring, conceding) + 1 - first_wins(conceding, scoring)) / 2

    def score_distribution(self, game_id: int, as_of: datetime) -> ScoreDist:
        game = self._game(game_id)
        snapshot = self._snapshot_for(game, db.format_ts(as_of))
        dist = self._distribution(game, self._game_inputs(game, snapshot), self._calibration(game["season"]))
        if snapshot == self.day_snapshot(game["date"]):  # later seasons' calibration fits will ask for this
            self._day_win.setdefault(game_id, derived.p_home_win_uncalibrated(dist))
        return dist

    def standings_rules(self) -> StandingsRules:
        return tiebreakers.standings_rules(self.config["standings.points_win"], self.config["standings.points_otl"])

    def playoff_format(self) -> PlayoffSpec:
        return tiebreakers.playoff_format(
            self.config["playoffs.division_qualifiers"],
            self.config["playoffs.wildcards_per_conference"],
            self.config["playoffs.series_best_of"],
            tuple(self.config["playoffs.home_games"]),
            self.config["playoffs.seeded_rounds"],
        )

    # --- Snapshots and games --------------------------------------------------------------------

    def day_snapshot(self, day: str) -> Snapshot:
        """The standard snapshot for predicting the games of `day` (YYYY-MM-DD)."""
        if day not in self._day_snapshots:
            self._day_snapshots[day] = Snapshot.before_first_game(self.conn, day, self.lead_minutes)
        return self._day_snapshots[day]

    def _game(self, game_id: int) -> sqlite3.Row:
        if game_id not in self._games:
            game = self.conn.execute("SELECT * FROM games WHERE game_id = ?", (game_id,)).fetchone()
            if game is None:
                raise KeyError(f"unknown game {game_id}")
            self._games[game_id] = game
        return self._games[game_id]

    def _snapshot_for(self, game: sqlite3.Row, as_of: str) -> Snapshot:
        if as_of >= game["start_ts"]:
            raise ValueError(f"as_of {as_of} is not before game {game['game_id']} starts ({game['start_ts']})")
        return Snapshot(as_of, game["date"])

    def _venue(self, game_id: int) -> tuple[float | None, bool]:
        """(the venue's clock minus Eastern time in minutes, neutral site): schedule facts, known in advance."""
        if game_id not in self._venues:
            row = self.conn.execute(
                "SELECT utc_offset_min - eastern_utc_offset_min, coalesce(neutral_site, 0)"
                " FROM game_venues WHERE game_id = ?",
                (game_id,),
            ).fetchone()
            self._venues[game_id] = (None, False) if row is None else (row[0], bool(row[1]))
        return self._venues[game_id]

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

    def _outcomes_before(self, season: int) -> pd.DataFrame:
        """Every completed game of earlier seasons, as known before `season` opens."""
        if season not in self._outcomes:
            self._outcomes[season] = self._season_start(season).read(
                self.conn, _OUTCOMES_SQL, season=season, regulation_periods=self.regulation_periods
            )
        return self._outcomes[season]

    # --- Ratings --------------------------------------------------------------------------------

    def _season_state(self, season: int, snapshot: Snapshot) -> SeasonState:
        key = (season, snapshot)
        if key not in self._states:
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
            latest = observations.drop_duplicates("attacker", keep="last")
            last_game = {
                int(team): (day, None if pd.isna(zone) else float(zone))
                for team, day, zone in zip(latest["attacker"], latest["date"], latest["zone_min"])
            }
            self._states[key] = SeasonState(ratings, games_played, last_game)
            self._latest[season] = ratings
        return self._states[key]

    def _observations(self, season: int, snapshot: Snapshot, n_teams: int) -> pd.DataFrame:
        rows = snapshot.read(
            self.conn, _OBSERVATIONS_SQL, season=season, regulation_periods=self.regulation_periods
        )
        ages = games_since(rows.drop_duplicates("game_id")["date"], n_teams)
        rows["age_games"] = rows["date"].map(ages).astype(float)
        rows["xg"] = pd.to_numeric(rows["xg"], errors="coerce")
        return rows

    def _prior(self, season: int) -> Prior:
        earlier = self._seasons_before(season)
        if not earlier:
            return opening_prior(*self.opening)
        return season_prior(
            self._final_ratings(earlier[-1], season), self._teams(season), self.prior_regression, self.predecessors
        )

    def _final_ratings(self, season: int, following: int) -> Ratings:
        """`season`'s ratings after its last game, as known before `following` opens."""
        return self._season_state(season, self._season_start(following)).ratings

    # --- Goalies --------------------------------------------------------------------------------

    def _goalie_appearances(self, snapshot: Snapshot) -> pd.DataFrame:
        """Every goalie appearance inside `snapshot`, extending the previous read when it can."""
        held = self._appearances
        if held is not None and held[0] == snapshot:
            return held[1]
        extends = held is not None and held[0].before_date <= snapshot.before_date and held[0].as_of <= snapshot.as_of
        have = held[0] if extends else Snapshot(as_of="", before_date="")  # nothing held: read from the start
        rows = snapshot.read(self.conn, _APPEARANCES_SQL, have_before_date=have.before_date, have_as_of=have.as_of)
        if extends and not held[1].empty:
            rows = held[1] if rows.empty else pd.concat([held[1], rows], ignore_index=True)
        self._appearances = (snapshot, rows)
        return rows

    def _goalie_state(self, season: int, snapshot: Snapshot, state: SeasonState) -> GoalieState:
        key = (season, snapshot)
        if key not in self._goalie_states:
            appearances = self._goalie_appearances(snapshot)
            ratings = goalies.rate_goalies(appearances, self.goalie.prior_shots)
            n_teams = len(self._teams(season))
            half_life, xg_weight = self.ratings_config.half_life_games, self.ratings_config.xg_weight
            earlier = self._seasons_before(season)
            previous = self._final_net_shares(earlier[-1], season, appearances) if earlier else _no_shares()
            previous_share = goals_share(self._final_ratings(earlier[-1], season), xg_weight) if earlier else 1.0
            current = self._net_shares(appearances, season, n_teams)
            prior_weight = self.ratings_config.prior_games * float(decay(2 * state.games_played / n_teams, half_life))
            teams = goalies.team_goaltending(
                current,
                previous,
                ratings,
                goals_share=goals_share(state.ratings, xg_weight),
                previous_goals_share=previous_share,
                prior_weight=prior_weight,
                prior_keep=1 - self.prior_regression,
            )
            self._goalie_states[key] = GoalieState(ratings, teams, goalies.start_odds(current, previous, prior_weight))
        return self._goalie_states[key]

    def _started_yesterday(self, snapshot: Snapshot) -> dict[int, int]:
        """team -> the goalie who started for it the day before the snapshot's game day (the one
        who faced the most shots)."""
        if snapshot not in self._yesterday_starters:
            yesterday = (date.fromisoformat(snapshot.before_date) - timedelta(days=1)).isoformat()
            appearances = self._goalie_appearances(snapshot)
            played = appearances[appearances["date"] == yesterday].sort_values(["shots", "goalie_id"], ascending=False)
            starters = played.drop_duplicates("team_id")[["team_id", "goalie_id"]]
            self._yesterday_starters[snapshot] = {
                int(team): int(goalie) for team, goalie in starters.itertuples(index=False)
            }
        return self._yesterday_starters[snapshot]

    def _rosters(self, snapshot: Snapshot) -> dict[int, list[int]]:
        """team -> its goalies on the latest list known before the snapshot; teams never listed are left out."""
        if snapshot not in self._roster_reads:
            rows = snapshot.read_known(self.conn, _ROSTERS_SQL)
            rosters: dict[int, list[int]] = {}
            for team, goalie in rows[["team_id", "goalie_id"]].itertuples(index=False):
                rosters.setdefault(int(team), []).append(int(goalie))
            self._roster_reads[snapshot] = rosters
        return self._roster_reads[snapshot]

    def _repeat_rate(self, season: int) -> float | None:
        """How often the goalie who started a back-to-back's first game started the second, in
        earlier seasons. None with nothing earlier: then the usual shares of starts stand."""
        if season not in self._repeat_rates:
            if not self._seasons_before(season):
                self._repeat_rates[season] = None
            else:
                rows = self._season_start(season).read(self.conn, _REPEAT_STARTS_SQL, season=season)
                self._repeat_rates[season] = float(rows["same"].mean()) if len(rows) else None
        return self._repeat_rates[season]

    def _starter_odds(
        self, season: int, snapshot: Snapshot, state: SeasonState, teams: tuple[int, int],
        starters: list[tuple[int, str] | None],
    ) -> tuple[tuple[StarterOdds, StarterOdds], tuple[str | None, str | None]]:
        """Per team, who starts with what chance, and where that comes from: a starter on record
        for certain; else, with `goalie.likely_starters`, the team's likeliest goalies ('likely');
        else nothing (its recent mix stands in)."""
        odds, sources = [], []
        for team, starter in zip(teams, starters):
            if starter is not None:
                odds.append(((starter[0], 1.0),))
                sources.append(starter[1])
            elif self.goalie.enabled and self.goalie.likely_starters > 0:
                likely = goalies.likely_starters(self._usual_shares(season, snapshot, state, team),
                                                 self._started_yesterday(snapshot).get(team),
                                                 self._repeat_rate(season), self.goalie.likely_starters)
                odds.append(likely)
                sources.append(LIKELY if likely else None)
            else:
                odds.append(())
                sources.append(None)
        return (odds[0], odds[1]), (sources[0], sources[1])

    def _usual_shares(self, season: int, snapshot: Snapshot, state: SeasonState, team: int) -> Mapping[int, float]:
        """The team's goalies' usual shares of its starts, among the goalies it lists now when a
        list is known (including any signed or traded for)."""
        start_odds = self._goalie_state(season, snapshot, state).start_odds
        usual = start_odds.get(team, {})
        roster = self._rosters(snapshot).get(team)
        return goalies.on_roster(usual, roster, goalies.workloads(start_odds)) if roster else usual

    def _in_net_the_day_before(self, snapshot: Snapshot) -> frozenset[int]:
        """Goalies who played on the day before the snapshot's game day."""
        if snapshot not in self._played_yesterday:
            yesterday = (date.fromisoformat(snapshot.before_date) - timedelta(days=1)).isoformat()
            appearances = self._goalie_appearances(snapshot)
            goalie_ids = appearances.loc[appearances["date"] == yesterday, "goalie_id"]
            self._played_yesterday[snapshot] = frozenset(int(goalie) for goalie in goalie_ids)
        return self._played_yesterday[snapshot]

    def _net_shares(self, appearances: pd.DataFrame, season: int, n_teams: int) -> pd.DataFrame:
        """Who was in net for each team in `season`'s games so far, weighted as the ratings weight those games."""
        rows = appearances[appearances["season"] == season]
        ages = games_since(rows.drop_duplicates("game_id")["date"], n_teams)
        weights = pd.Series(decay(ages.to_numpy(), self.ratings_config.half_life_games), index=ages.index)
        return goalies.net_shares(rows, weights)

    def _final_net_shares(self, season: int, following: int, appearances: pd.DataFrame) -> pd.DataFrame:
        """`season`'s net shares at its end, under the team ids of the `following` season."""
        if season not in self._final_shares:
            shares = self._net_shares(appearances, season, len(self._teams(season)))
            now = set(self._teams(following))
            successor = {old: new for new, old in self.predecessors.items() if new in now and old not in now}
            shares["team_id"] = shares["team_id"].replace(successor)
            self._final_shares[season] = shares
        return self._final_shares[season]

    def _starters(self, game: sqlite3.Row, snapshot: Snapshot) -> list[tuple[int, str] | None]:
        """(goalie, source) for the home and away team: announced before the snapshot, else the fallback."""
        announced = snapshot.read_known(self.conn, _PREGAME_STARTERS_SQL, game_id=game["game_id"])
        starters = []
        for team in (game["home_id"], game["away_id"]):
            starter = None if announced.empty else goalies.pregame_starter(announced[announced["team_id"] == team])
            if starter is None and self.goalie.use_actual_starters:
                starter = self._actual_starter(game["game_id"], team)
            starters.append(starter)
        return starters

    def _actual_starter(self, game_id: int, team_id: int) -> tuple[int, str] | None:
        """The goalie who did start. It is known only at puck drop, so this read is outside the
        snapshot on purpose: the one leak, used for games with no starter announcement on record
        (every backtested game) when `goalie.use_actual_starters` is on, and flagged in reports.
        """
        row = self.conn.execute(
            "SELECT goalie_id FROM goalie_starts WHERE game_id = ? AND team_id = ? AND status = ?",
            (game_id, team_id, ACTUAL),
        ).fetchone()
        return None if row is None else (row[0], ACTUAL)

    # --- Game inputs and means ------------------------------------------------------------------

    def day_inputs(self, game_id: int, day: str) -> GameInputs:
        """The game's inputs as of the standard snapshot of its own game day."""
        return self._game_inputs(self._game(game_id), self.day_snapshot(day))

    def day_means(self, game_id: int, day: str) -> tuple[float, float]:
        """The game's (home, away) means as predicted on its own game day."""
        game = self._game(game_id)
        return self._means(game["season"], self._game_inputs(game, self.day_snapshot(day)))

    def _game_inputs(self, game: sqlite3.Row, snapshot: Snapshot) -> GameInputs:
        key = (game["game_id"], snapshot)
        if key not in self._inputs:
            self._inputs[key] = self._build_inputs(game, snapshot)
        return self._inputs[key]

    def _build_inputs(self, game: sqlite3.Row, snapshot: Snapshot) -> GameInputs:
        state = self._season_state(game["season"], snapshot)
        teams = (game["home_id"], game["away_id"])
        zone, neutral = self._venue(game["game_id"])
        base = state.ratings.expected_goals(*teams, neutral=neutral)
        if not (self.goalie.enabled or self.situational.enabled):
            return GameInputs(base, (None, None), (None, None), (NO_TERMS, NO_TERMS))
        odds, sources = self._starter_odds(game["season"], snapshot, state, teams, self._starters(game, snapshot))
        unknown = (math.nan,) * len(SITUATION_TERMS)  # a part that is switched off leaves its terms unknown
        situations, edges = (unknown, unknown), (math.nan, math.nan)
        if self.situational.enabled:
            situations = self._situation_terms(game, zone, snapshot, state, teams, odds)
        if self.goalie.enabled:
            edges = self._goalie_edges(game["season"], snapshot, state, teams, odds)
        return GameInputs(
            base,
            tuple(side[0][0] if side else None for side in odds),
            sources,
            ((*situations[0], edges[0]), (*situations[1], edges[1])),
            odds,
        )

    def _goalie_edges(
        self,
        season: int,
        snapshot: Snapshot,
        state: SeasonState,
        teams: tuple[int, int],
        odds: tuple[StarterOdds, StarterOdds],
    ) -> tuple[float, float]:
        """The edge of the goalie the home team shoots on, and of the one the away team shoots on.

        With several possible starters it is their edges weighed by their chances; with none on
        record, the team's recent mix of goalies.
        """
        goalie_state = self._goalie_state(season, snapshot, state)
        per_shot = goalie_state.ratings.goals_per_shot
        edges = []
        for defending in (1, 0):  # the home team shoots on the away goalie, and the other way round
            team = goalie_state.teams.get(teams[defending], TeamGoaltending(0.0, 0.0))
            starters = odds[defending]
            if starters:
                edges.append(sum(chance * goalies.goalie_edge(goalie_state.ratings.of(goalie), team, per_shot)
                                 for goalie, chance in starters))
            else:
                edges.append(goalies.goalie_edge(team.expected, team, per_shot))
        return edges[0], edges[1]

    def _situation_terms(
        self,
        game: sqlite3.Row,
        zone: float | None,
        snapshot: Snapshot,
        state: SeasonState,
        teams: tuple[int, int],
        odds: tuple[StarterOdds, StarterOdds],
    ) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Situational terms for the home team's scoring and for the away team's. Whether the starter
        played yesterday is the chance that he did when the starter is not certain."""
        in_net_yesterday = self._in_net_the_day_before(snapshot)
        home, away = (
            team_situation(
                game["date"],
                zone,
                state.last_game.get(team),
                sum(chance for goalie, chance in starters if goalie in in_net_yesterday) if starters else None,
            )
            for team, starters in zip(teams, odds)
        )
        caps = (self.situational.rest_cap_days, self.situational.travel_cap_hours)
        return situation_terms(home, away, *caps), situation_terms(away, home, *caps)

    def _means(self, season: int, inputs: GameInputs) -> tuple[float, float]:
        """(home, away) scoring means: the ratings' means after the fitted adjustment."""
        adjustment = self._adjustment(season)
        home, away = (
            inputs.base[side] * math.exp(adjustment.log_factor(inputs.terms[side], SIDES[side])) for side in (0, 1)
        )
        return home, away

    def _adjustment(self, season: int) -> RateAdjustment:
        """The adjustment coefficients for `season`, fit on every earlier season's games.

        With nothing earlier, or nothing switched on, it is the priors alone: the goalie term at
        face value and no situational effect.
        """
        if season not in self._adjustments:
            prior_mean, prior_sd = self.coefficient_priors
            if not (self.goalie.enabled or self.situational.enabled) or not self._seasons_before(season):
                self._adjustments[season] = prior_adjustment(TERMS, prior_mean)
            else:
                self._adjustments[season] = self.fits.get(
                    "adjustment", season,
                    lambda: fit_rate_adjustment(TERMS, *self._adjustment_rows(season), prior_mean, prior_sd),
                    _encode_adjustment, _decode_adjustment,
                )
        return self._adjustments[season]

    def _adjustment_rows(self, season: int) -> tuple[list[float], list[float], list[tuple[float, ...]], list[str]]:
        """Every earlier-season game's goals, ratings means, terms and group, side by side, as
        predicted on its own game day: what the adjustment is fit on."""
        goals, expected, terms, groups = [], [], [], []
        for game in self._outcomes_before(season).itertuples(index=False):
            inputs = self.day_inputs(game.game_id, game.date)
            for side, scored in enumerate((game.home_goals, game.away_goals)):
                goals.append(scored)
                expected.append(inputs.base[side])
                terms.append(inputs.terms[side])
                groups.append(SIDES[side])
        return goals, expected, terms, groups

    # --- Game model and calibration -------------------------------------------------------------

    def _distribution(self, game: sqlite3.Row, inputs: GameInputs, calibration: PlattScaling) -> ScoreDist:
        lam_home, lam_away = self._means(game["season"], inputs)
        return game_model.score_distribution(
            lam_home,
            lam_away,
            self._game_params(game["season"]),
            playoff=game["game_type"] == PLAYOFFS,
            max_goals=self.max_goals,
            empty_net_leads=self.empty_net_leads,
            calibration=calibration,
        )

    def _game_params(self, season: int) -> GameParams:
        if season not in self._params:
            if not self._seasons_before(season):
                self._params[season] = self.opening_params
            else:
                self._params[season] = self.fits.get(
                    "game_params", season, lambda: fit_game_params(self._records_before(season), self.empty_net_leads),
                    _encode_game_params, _decode_game_params,
                )
        return self._params[season]

    def _records_before(self, season: int) -> list[GameRecord]:
        """Every earlier-season game with the means predicted for it on its own game day."""
        records = []
        for game in self._outcomes_before(season).itertuples(index=False):
            lam_home, lam_away = self.day_means(game.game_id, game.date)
            records.append(GameRecord(
                lam_home, lam_away, int(game.home_goals), int(game.away_goals), int(game.home_empty_net),
                int(game.away_empty_net), game.end_type, game.home_score > game.away_score, game.game_type == PLAYOFFS,
            ))
        return records

    def _calibration(self, season: int) -> PlattScaling:
        """Platt scaling for `season`, fit on earlier seasons: their uncalibrated win probabilities,
        as predicted on each game day, against who won. No earlier games, no scaling."""
        if season not in self._calibrations:
            earlier = self._seasons_before(season)[-self.calibration_seasons:] if self.calibrate else []
            self._calibrations[season] = PlattScaling() if not earlier else self.fits.get(
                "calibration", season, lambda: self._fit_calibration(season, earlier),
                lambda platt: [platt.intercept, platt.slope], lambda kept: PlattScaling(*map(float, kept)),
            )
        return self._calibrations[season]

    def _fit_calibration(self, season: int, earlier: list[int]) -> PlattScaling:
        outcomes = self._outcomes_before(season)
        games = outcomes[outcomes["season"].isin(earlier)]
        if games.empty:
            return PlattScaling()
        uncalibrated = [self._day_win_probability(game.game_id, game.date) for game in games.itertuples(index=False)]
        return fit_platt(uncalibrated, games["home_score"] > games["away_score"])

    def _day_win_probability(self, game_id: int, day: str) -> float:
        """The game's uncalibrated home win probability as predicted on its own game day."""
        if game_id not in self._day_win:
            dist = self._distribution(self._game(game_id), self.day_inputs(game_id, day), PlattScaling())
            self._day_win[game_id] = derived.p_home_win_uncalibrated(dist)
        return self._day_win[game_id]

    # --- Season simulation ----------------------------------------------------------------------

    def league(self, season: int) -> League:
        """The season's teams, in id order as the ratings list them, and their conference and division."""
        teams = self._teams(season)
        marks = ", ".join("?" * len(teams))
        rows = {row["team_id"]: row for row in self.conn.execute(
            f"SELECT team_id, conference, division FROM teams WHERE team_id IN ({marks})", teams)}
        unaligned = [team for team in teams if rows[team]["conference"] is None or rows[team]["division"] is None]
        if unaligned:
            raise ValueError(f"teams {unaligned} have no conference or division; run `nhl ingest`")
        return League(
            teams, tuple(rows[team]["conference"] for team in teams), tuple(rows[team]["division"] for team in teams)
        )

    def standings(self, season: int, snapshot: Snapshot) -> Standings:
        """`season`'s regular-season standings from the games played inside the snapshot."""
        league = self.league(season)
        fixtures = self._fixtures(season, snapshot)
        home_goals, away_goals, end = _results(fixtures)
        return Standings(league, _schedule(league, fixtures), home_goals, away_goals, end, self.standings_rules(),
                         forfeit=_forfeits(fixtures))

    def season_inputs(self, season: int, snapshot: Snapshot) -> SeasonInputs:
        """`season` as known at `snapshot`, for the season simulator.

        Results come only from games inside the snapshot. Later fixtures are schedule facts:
        teams, dates and venues. Their starters are unknown, so each team's recent mix of goalies
        stands in (never the goalie who did start), and their situational terms come from the
        schedule: rest and travel since the team's previous game on it, played or not. A playoff
        game between any two teams gets the goalie terms only: its date is unknown.
        """
        league = self.league(season)
        fixtures = self._fixtures(season, snapshot)
        home_goals, away_goals, end = _results(fixtures)
        edges = self._goalie_mix_edges(season, snapshot, league)
        params = self._game_params(season)
        return SeasonInputs(
            league=league,
            schedule=_schedule(league, fixtures),
            home_goals=home_goals,
            away_goals=away_goals,
            end=end,
            home_ice=1.0 - fixtures["neutral_site"].to_numpy(dtype=float),
            adjustment=self._schedule_adjustments(season, fixtures, end, league, edges),
            playoff_adjustment=self._playoff_adjustments(season, edges),
            posterior=self._ratings_posterior(season, snapshot),
            model=GameModel(self._distribution_at(season), 1.0 - params.ot_decided, params.shootout_home),
            playoff_wins=self._playoff_wins(season, snapshot, league),
            forfeit=_forfeits(fixtures),
        )

    def _fixtures(self, season: int, snapshot: Snapshot) -> pd.DataFrame:
        return snapshot.read_fixtures(
            self.conn, _FIXTURES_SQL, outcomes=_FIXTURE_OUTCOMES, season=season, game_type=REGULAR_SEASON,
            regulation_periods=self.regulation_periods,
        )

    def _ratings_posterior(self, season: int, snapshot: Snapshot) -> RatingsPosterior:
        """The uncertainty of the ratings `_season_state` fits at this snapshot, from the same inputs."""
        state = self._season_state(season, snapshot)
        teams = self._teams(season)
        return ratings_posterior(
            self._observations(season, snapshot, len(teams)),
            teams,
            self._prior(season),
            2 * state.games_played / len(teams),
            self.ratings_config,
            state.ratings,
        )

    def _goalie_mix_edges(self, season: int, snapshot: Snapshot, league: League) -> np.ndarray:
        """Per team (league order): the edge of its recent mix of goalies, the starter when he is unknown.

        NaN (no effect) with the goalie adjustment off.
        """
        if not self.goalie.enabled:
            return np.full(len(league.teams), math.nan)
        goalie_state = self._goalie_state(season, snapshot, self._season_state(season, snapshot))
        edges = []
        for team in league.teams:
            goaltending = goalie_state.teams.get(team, TeamGoaltending(0.0, 0.0))
            edges.append(goalies.goalie_edge(goaltending.expected, goaltending, goalie_state.ratings.goals_per_shot))
        return np.array(edges)

    def _schedule_adjustments(
        self, season: int, fixtures: pd.DataFrame, end: np.ndarray, league: League, edges: np.ndarray
    ) -> np.ndarray:
        """(games, 2): the fitted adjustment of each unplayed game's home and away means."""
        adjustment = self._adjustment(season)
        caps = (self.situational.rest_cap_days, self.situational.travel_cap_hours)
        unknown = (math.nan,) * len(SITUATION_TERMS)
        last_game: dict[int, tuple[str, float | None]] = {}
        out = np.zeros((len(fixtures), 2))
        for index, game in enumerate(fixtures.itertuples(index=False)):
            zone = None if pd.isna(game.zone_min) else float(game.zone_min)
            teams = (game.home_id, game.away_id)
            if end[index] == UNPLAYED:
                situations = (unknown, unknown)
                if self.situational.enabled:
                    home, away = (team_situation(game.date, zone, last_game.get(team), None) for team in teams)
                    situations = (situation_terms(home, away, *caps), situation_terms(away, home, *caps))
                faced = [edges[league.position(team)] for team in reversed(teams)]  # the goalie each side shoots on
                out[index] = [adjustment.log_factor((*situations[side], faced[side]), SIDES[side]) for side in (0, 1)]
            for team in teams:
                last_game[team] = (game.date, zone)
        return out

    def _playoff_adjustments(self, season: int, edges: np.ndarray) -> np.ndarray:
        """(teams, teams, 2): the adjustment of a playoff game's means, home team first: goalies only."""
        adjustment = self._adjustment(season)
        unknown = (math.nan,) * len(SITUATION_TERMS)
        home = [adjustment.log_factor((*unknown, edge), SIDES[0]) for edge in edges]  # by the away team's goalies
        away = [adjustment.log_factor((*unknown, edge), SIDES[1]) for edge in edges]  # by the home team's goalies
        n = len(edges)
        return np.stack([np.tile(home, (n, 1)), np.tile(away, (n, 1)).T], axis=-1)

    def _distribution_at(self, season: int) -> Callable[[float, float, bool], ScoreDist]:
        """The season's score model at any means: (home mean, away mean, playoff game) -> ScoreDist."""
        params, calibration = self._game_params(season), self._calibration(season)

        def distribution(lam_home: float, lam_away: float, playoff: bool) -> ScoreDist:
            return game_model.score_distribution(
                lam_home, lam_away, params, playoff=playoff, max_goals=self.max_goals,
                empty_net_leads=self.empty_net_leads, calibration=calibration,
            )

        return distribution

    def _playoff_wins(self, season: int, snapshot: Snapshot, league: League) -> dict[tuple[int, int], int]:
        """(winner, loser) league positions -> playoff games won, from the playoff games inside the snapshot."""
        rows = snapshot.read(self.conn, _PLAYOFF_RESULTS_SQL, season=season, game_type=PLAYOFFS)
        wins: Counter[tuple[int, int]] = Counter()
        for game in rows.itertuples(index=False):
            teams = (game.home_id, game.away_id) if game.home_score > game.away_score else (game.away_id, game.home_id)
            wins[league.position(teams[0]), league.position(teams[1])] += 1
        return dict(wins)


def _schedule(league: League, fixtures: pd.DataFrame) -> Schedule:
    return Schedule([league.position(team) for team in fixtures["home_id"]],
                    [league.position(team) for team in fixtures["away_id"]])


def _results(fixtures: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Final scores and end types of the fixtures (end UNPLAYED and scores 0 for games without a result)."""
    end = np.array([UNPLAYED if pd.isna(kind) else derived.END_TYPES.index(kind) for kind in fixtures["end_type"]],
                   dtype=np.int64)
    scores = (fixtures[column].fillna(0).to_numpy(dtype=np.int64) for column in ("home_score", "away_score"))
    return *scores, end


def _forfeits(fixtures: pd.DataFrame) -> np.ndarray:
    """Per fixture: its overtime loser forfeited the point (see _FIXTURES_SQL)."""
    return fixtures["forfeit"].fillna(0).to_numpy(dtype=bool)


def _no_shares() -> pd.DataFrame:
    return pd.DataFrame(columns=list(goalies.SHARE_COLUMNS))


def _season_window(setting: int | str) -> int:
    """`calibration.train_seasons` as a slice length: "all" keeps every earlier season."""
    if setting == "all":
        return 0  # seasons[-0:] is the whole list
    if isinstance(setting, bool) or not isinstance(setting, int) or setting < 1:
        raise ValueError(f'calibration.train_seasons must be "all" or a positive whole number, got {setting!r}')
    return setting


# --- Fits kept between runs (core.data.fit_cache): to JSON and back, exactly ----------------------------


def _encode_adjustment(adjustment: RateAdjustment) -> dict[str, Any]:
    return {"names": list(adjustment.names), "coefficients": list(adjustment.coefficients),
            "typical": {group: list(values) for group, values in adjustment.typical.items()}}


def _decode_adjustment(kept: dict[str, Any]) -> RateAdjustment:
    if tuple(kept["names"]) != TERMS:
        raise ValueError("kept for other terms")
    return RateAdjustment(tuple(kept["names"]), tuple(map(float, kept["coefficients"])),
                          {group: tuple(map(float, values)) for group, values in kept["typical"].items()})


def _encode_game_params(params: GameParams) -> dict[str, Any]:
    return {name: list(value) if isinstance(value, tuple) else value for name, value in params.__dict__.items()}


def _decode_game_params(kept: dict[str, Any]) -> GameParams:
    return GameParams(**{name: tuple(map(float, value)) if isinstance(value, list) else float(value)
                         for name, value in kept.items()})
