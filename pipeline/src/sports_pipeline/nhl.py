"""The NHL model, as the pipeline sees it: what a training run is, and what a model version holds.

A training run is the model's walk-forward backtest: every finished game predicted from what was
known before it, then scored. `evaluate()` runs it (or reads it back when this exact model version
is already stored) for the model and for its baselines, which are the same code with a few
settings changed.

A model version is a bundle: the parameters fitted for the current season (the score model, the
win-probability calibration, the situational and goalie coefficients, the expected-goals model),
the settings, and the code version that fitted them. `write_bundle()` collects it; `GameModel`
serves its last stage - two teams' expected goals in, win, overtime and total out - so a
registered version can be loaded and called without the model's database.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

for _threads in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):  # as the model's own CLI does
    os.environ.setdefault(_threads, "1")

import mlflow.pyfunc  # noqa: E402
import pandas as pd  # noqa: E402

NAME = "nhl"
REGISTERED_MODEL = "nhl-game-model"
# Settings that say where things are or how they're shown, not what the model does.
NOT_MODEL_SETTINGS = ("paths", "ingest", "odds_source", "espn_odds", "odds_api", "betting", "daily", "power_rankings")
METRICS = ("log_loss", "brier", "accuracy", "ece", "totals_mae", "totals_bias")


@dataclass(frozen=True)
class Run:
    """One forecast of the backtest, ready to log."""

    name: str                     # 'Model', 'Ratings only', ...
    model_version: str            # '<commit>+<settings digest>', or 'baseline' for a forecast with no model
    changed: dict[str, Any]       # the settings this forecast changes from the model's
    pooled: dict[str, float]      # metrics over every scored season
    by_season: dict[int, dict[str, float]]
    games: int


@dataclass(frozen=True)
class Evaluation:
    runs: list[Run]
    settings: dict[str, Any]      # the model's settings, flattened to dotted keys
    seasons: tuple[int, ...]      # the seasons scored
    data_digest: str              # what the data looked like: changes when any earlier season's data does
    report_markdown: str
    calibration_svg: str
    current_season: int


def _config():
    from core.config import PROJECT_ROOT, load_config

    return load_config(PROJECT_ROOT / "config" / "nhl.yaml")


def _flatten(values: dict, prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in values.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, dotted + "."))
        else:
            flat[dotted] = value
    return flat


def evaluate(rerun: bool = False) -> Evaluation:
    """Backtest the model and its baselines and score them. Reads a stored backtest back when this
    exact version has one (seconds); otherwise runs it (minutes) and stores it, as `nhl report` does."""
    from contextlib import closing

    from core.config import model_version
    from core.data import db, fit_cache
    from pipelines import backtest_report

    config = _config()
    with closing(db.connect(config.path("paths.db"))) as conn:
        db.migrate(conn)
        result = backtest_report.run(conn, config, rerun=rerun)
        digests = fit_cache._data_digests(conn)
        (current,) = conn.execute("SELECT MAX(season) FROM games").fetchone()
    comparison = result.comparison
    runs = []
    for name, pooled in comparison.pooled.items():
        runs.append(Run(
            name=name,
            model_version=result.versions.get(name, "baseline"),
            changed=dict(backtest_report.VARIANTS.get(name, {})),
            pooled={m: float(getattr(pooled, m)) for m in METRICS},
            by_season={int(s): {m: float(getattr(scores, m)) for m in METRICS}
                       for s, scores in comparison.by_season[name].items()},
            games=int(pooled.games),
        ))
    settings = _flatten({k: v for k, v in config.values.items() if k not in NOT_MODEL_SETTINGS})
    digest = hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()[:12]
    assert model_version(config) == result.versions[backtest_report.MODEL]
    return Evaluation(runs, settings, tuple(int(s) for s in comparison.seasons), digest,
                      backtest_report.report_markdown(result), backtest_report.calibration_svg(result), int(current))


def write_bundle(folder: Path, evaluation: Evaluation) -> Path:
    """Collect the model version into `folder`: the current season's fitted parameters, the
    settings and the code version. Returns the folder."""
    from contextlib import closing

    from core.config import model_version
    from core.data import db

    config = _config()
    fits = config.path("paths.db").parent / "fits"
    season = evaluation.current_season
    folder.mkdir(parents=True, exist_ok=True)
    fitted = {}
    for kind in ("game_params", "calibration", "adjustment", "uncertainty_scale"):
        files = sorted(fits.glob(f"{kind}-{season}-*.json"), key=lambda p: p.stat().st_mtime)
        if files:  # the newest: the one fitted by the code and data in force
            fitted[kind] = json.loads(files[-1].read_text(encoding="utf-8"))
    for required in ("game_params", "calibration"):
        if required not in fitted:
            raise FileNotFoundError(f"no fitted {required} for {season} in {fits}: run `nhl daily` or `nhl report` first")
    with closing(db.connect(config.path("paths.db"))) as conn:
        row = conn.execute("SELECT train_seasons, spec, coefficients, n_train FROM xg_models WHERE season = ?",
                           (season,)).fetchone()
    if row is not None:
        fitted["xg_model"] = {"train_seasons": row[0], "spec": json.loads(row[1]), "coefficients": json.loads(row[2]),
                              "n_train": row[3]}
    bundle = {
        "model": NAME,
        "model_version": model_version(config),
        "season": season,
        "data_digest": evaluation.data_digest,
        "score_model": {"max_goals": config["score_model.max_goals"],
                        "empty_net_leads": list(config["score_model.empty_net_leads"])},
        "fitted": fitted,
        "settings": evaluation.settings,
    }
    (folder / "bundle.json").write_text(json.dumps(bundle, indent=1, default=str), encoding="utf-8")
    return folder


class GameModel(mlflow.pyfunc.PythonModel):
    """The game model's last stage, from a bundle: each row's `lam_home` and `lam_away` (the two
    teams' expected regulation goals, which the ratings and adjustments produce) become the
    calibrated chance the home team wins, the chance of overtime, and the expected total goals."""

    def load_context(self, context) -> None:
        self.bundle = json.loads(Path(context.artifacts["bundle"], "bundle.json").read_text(encoding="utf-8"))

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        from core.eval.calibration import PlattScaling
        from core.game_model import derived
        from sports.nhl.game_model import GameParams, score_distribution

        fitted, score_model = self.bundle["fitted"], self.bundle["score_model"]
        game = dict(fitted["game_params"])
        game_params = GameParams(**{**game, "empty_net": tuple(game["empty_net"]),
                                    "empty_net_twice": tuple(game.get("empty_net_twice", ()))})
        intercept, slope = fitted["calibration"]
        rows = []
        for lam_home, lam_away in zip(model_input["lam_home"], model_input["lam_away"]):
            dist = score_distribution(float(lam_home), float(lam_away), game_params, playoff=False,
                                      max_goals=score_model["max_goals"], empty_net_leads=score_model["empty_net_leads"],
                                      calibration=PlattScaling(intercept, slope))
            rows.append({"p_home_win": derived.p_home_win(dist), "p_overtime": derived.p_regulation_tie(dist),
                         "expected_total": derived.expected_total(dist)})
        return pd.DataFrame(rows, index=model_input.index)


def run_dict(run: Run) -> dict:
    return asdict(run)
