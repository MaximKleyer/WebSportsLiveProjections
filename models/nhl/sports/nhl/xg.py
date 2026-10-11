"""Expected goals (xG): a walk-forward logistic model of unblocked shot attempts.

The model that scores season S is fit only on shots from seasons before S (CLAUDE.md), so the
first season's shots get no xG. Features: shot distance and angle as linear splines (knots in
config), shot type, rebound (the team's previous attempt came within `rebound_window_s`), rush
(the previous located event was outside the offensive zone, within `rush_window_s`) and strength
state (shooter vs defender skaters). Empty-net attempts and penalty shots are outside the model.
Faceoffs do not start rushes: shots within seconds of a neutral-zone draw scored 0.1% of the time.

Training seasons are weighted by recency (`season_half_life`): the league's shot recording
drifts. Rebounds converted 17.0% of the time in 2021-22 but 9.9% in 2025-26 while their count
rose 42%, so an equal-weight fit over-predicts rebounds in later seasons.

Each season with shots is also a held-out test: the model's log loss against a distance-only
logistic baseline fit on the same seasons with the same weights.

`run` refits every model and rescores every shot (`nhl xg`). `bring_up_to_date` (`nhl daily`)
scores only shots that lack xG, with the stored models, whenever that gives what `run` would.
"""

import json
import sqlite3
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields

import numpy as np
import pandas as pd
from scipy.special import expit

from core.config import Config, pins_code
from core.data import db
from core.eval.calibration import ReliabilityBin, reliability_bins
from core.eval.metrics import expected_calibration_error, log_loss
from core.eval.plots import reliability_svg

Coefficients = dict[str, float]


class XgError(RuntimeError):
    """The xG model could not be fit."""


@dataclass(frozen=True)
class XgSpec:
    """Everything that defines a model's features and fit; stored with every fitted model."""

    goal_line_x: float
    blue_line_x: float
    rebound_window_s: int
    rush_window_s: int
    rush_triggers: tuple[str, ...]  # event types that can start a rush; a faceoff is a set play, not one
    skaters: tuple[int, int]  # inclusive range for both teams; outside it (penalty shots) is not modeled
    distance_knots_ft: tuple[float, ...]
    angle_knots_deg: tuple[float, ...]
    shot_types: tuple[str, ...]  # the first level is the reference; unlisted types count as "other"
    strength_states: tuple[str, ...]  # likewise, e.g. "5v4" = 5 shooting skaters vs 4
    min_term_shots: int  # a term needs this many nonzero training shots, or it is left out of the fit
    season_half_life: float  # training weight halves for each season further back

    @classmethod
    def from_config(cls, config: Config) -> "XgSpec":
        values = {spec.name: config[f"xg.{spec.name}"] for spec in fields(cls)}
        return cls(**{name: tuple(value) if isinstance(value, list) else value for name, value in values.items()})


# --- Data -------------------------------------------------------------------------------------

_SHOTS_SQL = """
SELECT s.game_id, s.event_id, g.season, s.event_type = 'goal' AS goal, s.x, s.y, s.shot_type,
       s.shooter_skaters, s.defender_skaters, s.empty_net, s.prev_shot_gap_s, s.prev_event_gap_s,
       s.prev_event_x, s.prev_event_type{xg}
FROM shots s JOIN games g USING (game_id)
"""


def load_shots(conn: sqlite3.Connection, *, with_xg: bool = False) -> pd.DataFrame:
    """Every shot; `with_xg` adds each one's stored xG (None where it has none)."""
    cursor = conn.execute(_SHOTS_SQL.format(xg=", s.xg" if with_xg else ""))
    columns = [column[0] for column in cursor.description]
    return pd.DataFrame([tuple(row) for row in cursor], columns=columns)


def in_scope(shots: pd.DataFrame, spec: XgSpec) -> pd.Series:
    """Attempts the model covers: a goalie in net, known location, 3-6 skaters a side."""
    low, high = spec.skaters
    return (
        (shots["empty_net"] == 0)
        & shots["x"].notna()
        & shots["y"].notna()
        & shots["shooter_skaters"].between(low, high)
        & shots["defender_skaters"].between(low, high)
    )


# --- Features and fitting ---------------------------------------------------------------------


def design(shots: pd.DataFrame, spec: XgSpec, *, distance_only: bool = False) -> pd.DataFrame:
    """Model matrix for in-scope shots; `distance_only` gives the baseline's matrix."""
    depth = spec.goal_line_x - shots["x"].to_numpy(float)  # negative behind the goal line
    width = np.abs(shots["y"].to_numpy(float))
    distance = np.hypot(depth, width)
    columns = {"intercept": np.ones(len(shots)), **_spline("distance", distance, spec.distance_knots_ft)}
    if not distance_only:
        angle = np.degrees(np.arctan2(width, depth))  # 0 = straight on; over 90 = from behind the net
        strength = (
            shots["shooter_skaters"].astype("Int64").astype(str) + "v" + shots["defender_skaters"].astype("Int64").astype(str)
        )
        columns |= _spline("angle", angle, spec.angle_knots_deg)
        columns |= _indicators("type", shots["shot_type"], spec.shot_types)
        columns |= _indicators("strength", strength, spec.strength_states)
        columns["rebound"] = (shots["prev_shot_gap_s"] <= spec.rebound_window_s).to_numpy(float)
        columns["rush"] = (
            (shots["prev_event_gap_s"] <= spec.rush_window_s)
            & (shots["prev_event_x"] < spec.blue_line_x)
            & shots["prev_event_type"].isin(spec.rush_triggers)
        ).to_numpy(float)
    return pd.DataFrame(columns, index=shots.index)


def _spline(name: str, values: np.ndarray, knots: tuple[float, ...]) -> dict[str, np.ndarray]:
    """Linear spline: the value plus one hinge max(0, value - knot) per knot."""
    return {name: values, **{f"{name}>{knot:g}": np.maximum(values - knot, 0.0) for knot in knots}}


def _indicators(name: str, values: pd.Series, levels: tuple[str, ...]) -> dict[str, np.ndarray]:
    """One indicator per level after the reference (the first); anything else is "other"."""
    labels = values.where(values.isin(levels), "other")
    return {f"{name}={level}": (labels == level).to_numpy(float) for level in (*levels[1:], "other")}


def fit(features: pd.DataFrame, goals: np.ndarray, weights: np.ndarray, min_term_shots: int) -> Coefficients:
    """Weighted maximum-likelihood logistic coefficients.

    Terms nonzero on fewer than `min_term_shots` shots are left out: a level seen a handful of
    times (one "other" shot type in 2021-22, a goal) separates perfectly and never converges.
    Its shots then count as the reference level.
    """
    used = [
        column
        for column in features.columns
        if column == "intercept"
        or (features[column].nunique() > 1 and (features[column] != 0).sum() >= min_term_shots)
    ]
    import statsmodels.api as sm  # here, not at the top: it takes half a second to load

    result = sm.GLM(goals, features[used], family=sm.families.Binomial(), freq_weights=weights).fit()
    if not result.converged:
        raise XgError("the logistic fit did not converge")
    return {name: float(value) for name, value in result.params.items()}


def season_weights(seasons: pd.Series, target: int, half_life: float) -> np.ndarray:
    """Per-shot training weight: 1 for the season before `target`, halving every `half_life` seasons back."""
    seasons_back = target // 10000 - seasons.to_numpy() // 10000
    return 0.5 ** ((seasons_back - 1) / half_life)


def predict(features: pd.DataFrame, coefficients: Coefficients) -> np.ndarray:
    names = list(coefficients)
    return expit(features[names].to_numpy() @ np.array([coefficients[name] for name in names]))


# --- Walk-forward run -------------------------------------------------------------------------


@dataclass(frozen=True)
class SeasonEvaluation:
    season: int
    train_seasons: tuple[int, ...]
    shots: int
    goals: int
    log_loss: float
    baseline_log_loss: float
    ece: float


@dataclass(frozen=True)
class XgRun:
    evaluations: list[SeasonEvaluation]
    models: dict[int, tuple[tuple[int, ...], Coefficients]]  # season -> (train seasons, coefficients)
    model_bins: list[ReliabilityBin]  # all held-out shots pooled
    baseline_bins: list[ReliabilityBin]


def run(conn: sqlite3.Connection, spec: XgSpec, *, model_version: str, n_bins: int) -> XgRun:
    """Fit one model per season on earlier seasons, score every shot, evaluate held-out seasons."""
    shots = load_shots(conn)
    scope = in_scope(shots, spec)
    xg = pd.Series(np.nan, index=shots.index)
    evaluations, models, pooled = [], {}, []
    for season in [row[0] for row in conn.execute("SELECT DISTINCT season FROM games ORDER BY season")]:
        train = shots[scope & (shots["season"] < season)]
        if train.empty:
            continue  # nothing earlier to learn from: this season's shots keep no xG
        train_seasons = tuple(int(value) for value in sorted(train["season"].unique()))
        weights = season_weights(train["season"], season, spec.season_half_life)
        coefficients = fit(design(train, spec), train["goal"].to_numpy(), weights, spec.min_term_shots)
        models[season] = (train_seasons, coefficients)
        test = shots[scope & (shots["season"] == season)]
        if test.empty:
            continue
        predicted = predict(design(test, spec), coefficients)
        xg[test.index] = predicted
        baseline_fit = fit(
            design(train, spec, distance_only=True), train["goal"].to_numpy(), weights, spec.min_term_shots
        )
        baseline = predict(design(test, spec, distance_only=True), baseline_fit)
        goals = test["goal"].to_numpy()
        evaluations.append(SeasonEvaluation(
            season, train_seasons, len(test), int(goals.sum()), log_loss(predicted, goals),
            log_loss(baseline, goals), expected_calibration_error(predicted, goals, n_bins),
        ))
        pooled.append((predicted, baseline, goals))
    _write(conn, shots, xg, models, spec, model_version)
    if not pooled:
        return XgRun(evaluations, models, [], [])
    model_all, baseline_all, goals_all = (np.concatenate(parts) for parts in zip(*pooled))
    return XgRun(
        evaluations,
        models,
        reliability_bins(model_all, goals_all, n_bins),
        reliability_bins(baseline_all, goals_all, n_bins),
    )


@dataclass(frozen=True)
class XgUpdate:
    refit: bool  # every model refit and every shot rescored (`run`), or only the shots that lacked xG
    scored: int  # shots that lacked xG and now have it (all scored shots after a refit)


def bring_up_to_date(conn: sqlite3.Connection, spec: XgSpec, *, model_version: str, n_bins: int) -> XgUpdate:
    """xG for the shots that should have it and don't: those of games played since the last fit.

    Season S's model is fit only on seasons before S, so a night of games changes no model, and
    each season's stored coefficients score its new shots exactly as `run` would - without
    refitting every model and rewriting every shot. That holds while each stored model was fit
    under this spec, by code pinned to a commit (`model_version`), on exactly the training shots
    there are now. Otherwise (a new season, an edited earlier season, a new spec or commit, or
    no stored models) this is `run`.
    """
    shots = load_shots(conn, with_xg=True)
    scope = in_scope(shots, spec)
    stored = {row[0]: row[1:] for row in conn.execute(
        "SELECT season, train_seasons, spec, coefficients, n_train, model_version FROM xg_models")}
    # Every model `run` would fit - not only those with shots to score: a late game in an
    # earlier season changes the models of the seasons after it.
    trains = {}
    for (season,) in conn.execute("SELECT DISTINCT season FROM games ORDER BY season"):
        train = scope & (shots["season"] < season)
        if train.any():  # else nothing earlier to learn from: no model, and its shots keep no xG
            trains[season] = train
    current = pins_code(model_version) and set(stored) == set(trains) and all(
        stored[season][4] == model_version
        and stored[season][1] == json.dumps(asdict(spec))
        and stored[season][3] == int(train.sum())
        and json.loads(stored[season][0]) == sorted(int(value) for value in shots.loc[train, "season"].unique())
        for season, train in trains.items()
    )
    if not current:
        result = run(conn, spec, model_version=model_version, n_bins=n_bins)
        return XgUpdate(refit=True, scored=sum(e.shots for e in result.evaluations))
    to_score = []
    for season in trains:
        test = shots[scope & (shots["season"] == season)]
        lacking = test["xg"].isna().to_numpy()
        if lacking.any():
            # The whole season through the model, as `run` scores it: the numeric library rounds a
            # product by the matrix's size, so only the same matrix gives the same last digit.
            predicted = predict(design(test, spec), json.loads(stored[season][2]))
            to_score.append((test[lacking], predicted[lacking]))
    with db.transaction(conn):
        for test, predicted in to_score:
            conn.executemany(
                "UPDATE shots SET xg = ? WHERE game_id = ? AND event_id = ?",
                zip(predicted.tolist(), test["game_id"].tolist(), test["event_id"].tolist()),
            )
        _write_totals(conn)
    return XgUpdate(refit=False, scored=sum(len(test) for test, _ in to_score))


_TEAM_XG = """
UPDATE team_game_stats AS t SET xg = a.xg, xg_5v5 = a.xg_5v5
FROM (
    SELECT s.game_id, s.team_id, total(s.xg) AS xg,
           total(CASE WHEN s.shooter_skaters = 5 AND s.defender_skaters = 5 THEN s.xg END) AS xg_5v5
    FROM shots s JOIN games g USING (game_id)
    WHERE g.season IN (SELECT season FROM xg_models)
    GROUP BY s.game_id, s.team_id
) AS a
WHERE t.game_id = a.game_id AND t.team_id = a.team_id
"""
_TEAM_XGA = """
UPDATE team_game_stats AS t SET xga_5v5 = o.xg_5v5
FROM team_game_stats AS o
WHERE o.game_id = t.game_id AND o.team_id <> t.team_id AND o.xg_5v5 IS NOT NULL
"""
# `+s.goalie_id` keeps SQLite on the shots' primary key (a game's ~90 shots) rather than the
# goalie index (a goalie's whole career, up to ~14,000 shots, once per game played): 192 s -> 0.5 s
# on 2026-10's database, with the same sums.
_GOALIE_XGA = """
UPDATE goalie_games AS gg
SET xg_against = (SELECT total(s.xg) FROM shots s WHERE s.game_id = gg.game_id AND +s.goalie_id = gg.goalie_id)
WHERE gg.game_id IN (SELECT game_id FROM games WHERE season IN (SELECT season FROM xg_models))
"""


def _write(
    conn: sqlite3.Connection,
    shots: pd.DataFrame,
    xg: pd.Series,
    models: Mapping[int, tuple[tuple[int, ...], Coefficients]],
    spec: XgSpec,
    model_version: str,
) -> None:
    """Replace every shot's xG, the per-game sums built from them, and the stored models."""
    scored = xg.notna()
    created = db.now_ts()
    with db.transaction(conn):
        conn.execute("DELETE FROM xg_models")
        conn.executemany(
            "INSERT INTO xg_models (season, train_seasons, spec, coefficients, n_train, model_version, created_ts)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (season, json.dumps(train), json.dumps(asdict(spec)), json.dumps(coefficients),
                 int(((shots["season"] < season) & in_scope(shots, spec)).sum()), model_version, created)
                for season, (train, coefficients) in models.items()
            ],
        )
        conn.execute("UPDATE shots SET xg = NULL")
        conn.executemany(
            "UPDATE shots SET xg = ? WHERE game_id = ? AND event_id = ?",
            zip(xg[scored].tolist(), shots.loc[scored, "game_id"].tolist(), shots.loc[scored, "event_id"].tolist()),
        )
        _write_totals(conn)


def _write_totals(conn: sqlite3.Connection) -> None:
    """Rebuild the per-game sums from the shots' xG (inside the caller's transaction)."""
    conn.execute("UPDATE team_game_stats SET xg = NULL, xg_5v5 = NULL, xga_5v5 = NULL")
    conn.execute("UPDATE goalie_games SET xg_against = NULL")
    for statement in (_TEAM_XG, _TEAM_XGA, _GOALIE_XGA):
        conn.execute(statement)


# --- Report -----------------------------------------------------------------------------------


def season_label(season: int) -> str:
    """20222023 -> '2022-23'."""
    return f"{season // 10000}-{season % 100:02d}"


def passed(result: XgRun) -> bool:
    """Phase 2 acceptance: every held-out season beats the distance-only baseline."""
    return bool(result.evaluations) and all(e.log_loss < e.baseline_log_loss for e in result.evaluations)


def calibration_svg(result: XgRun) -> str:
    first, last = result.evaluations[0].season, result.evaluations[-1].season
    return reliability_svg(
        {"xG model": result.model_bins, "Distance only": result.baseline_bins},
        title="xG calibration on held-out seasons",
        subtitle=f"{season_label(first)} to {season_label(last)}; each season scored by a model fit on earlier ones",
        x_label=f"Predicted goal probability (mean of each of {len(result.model_bins)} equal-count bins)",
        y_label="Observed goal rate",
        unit="shots",
    )


def report_markdown(result: XgRun, model_version: str) -> str:
    lines = [
        "# xG model: held-out evaluation",
        "",
        f"Model version `{model_version}`. Each season's unblocked attempts are scored by a logistic model fit",
        "only on earlier seasons; empty-net attempts and penalty shots are excluded. Acceptance: held-out log",
        f"loss below a distance-only baseline in every season: **{'PASS' if passed(result) else 'FAIL'}**.",
        "",
        "| Season | Trained on | Shots | Goal rate | Log loss | Distance only | Improvement | ECE |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for e in result.evaluations:
        trained = f"{season_label(e.train_seasons[0])} to {season_label(e.train_seasons[-1])}"
        lines.append(
            f"| {season_label(e.season)} | {trained} | {e.shots:,} | {e.goals / e.shots:.2%} | {e.log_loss:.4f}"
            f" | {e.baseline_log_loss:.4f} | {1 - e.log_loss / e.baseline_log_loss:.2%} | {e.ece:.2%} |"
        )
    lines += [
        "",
        "Calibration plot: [xg_calibration.svg](xg_calibration.svg). The same bins as a table:",
        "",
        "| Bin | Shots | xG model: predicted | observed | Distance only: predicted | observed |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for index, (model, base) in enumerate(zip(result.model_bins, result.baseline_bins), start=1):
        lines.append(
            f"| {index} | {model.count:,} | {model.mean_predicted:.2%} | {model.observed_rate:.2%}"
            f" | {base.mean_predicted:.2%} | {base.observed_rate:.2%} |"
        )
    latest = max(result.models)
    train, coefficients = result.models[latest]
    lines += [
        "",
        f"## Coefficients of the model for {season_label(latest)}"
        f" (fit on {season_label(train[0])} to {season_label(train[-1])})",
        "",
        "| Feature | Coefficient |",
        "|---|---:|",
        *(f"| `{name}` | {value:+.4f} |" for name, value in coefficients.items()),
        "",
    ]
    return "\n".join(lines)
