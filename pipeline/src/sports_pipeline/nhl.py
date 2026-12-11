"""The NHL model, as the pipeline sees it: what a training run is, and what a model version holds.

A training run is the model's walk-forward backtest: every finished game predicted from what was
known before it, then scored. `evaluate()` runs it (or reads it back when this exact model version
is already stored) for the model and for its baselines, which are the same code with a few
settings changed.

The model always runs in its own environment: `evaluate()` starts nhl_worker.py with the model's
project (`uv run --project models/nhl`), so the backtest uses exactly the library versions the
model is pinned to, whatever the pipeline itself has installed.

A model version is a bundle: the parameters fitted for the current season (the score model, the
win-probability calibration, the situational and goalie coefficients, the expected-goals model),
the settings, and the code version that fitted them. `GameModel` serves its last stage - two
teams' expected goals in; win, overtime and total out - so a registered version can be loaded and
called without the model's database.
"""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow.pyfunc
import pandas as pd

NAME = "nhl"
REGISTERED_MODEL = "nhl-game-model"
REPO = Path(__file__).resolve().parents[3]
MODEL_DIR = REPO / "models" / "nhl"
WORKER = Path(__file__).with_name("nhl_worker.py")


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
    bundle: Path | None = None    # the folder holding bundle.json, when one was asked for


def _in_model_env(*args: str) -> dict:
    """Run nhl_worker.py with the model's own locked environment; returns what it wrote."""
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv is not on PATH: it runs the model in its own environment")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out.json"
        command = [uv, "run", "--quiet", "--project", str(MODEL_DIR), "python", str(WORKER), args[0], str(out), *args[1:]]
        done = subprocess.run(command, cwd=MODEL_DIR, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if done.returncode != 0:
            raise RuntimeError(f"the NHL model's run failed:\n{done.stdout[-2000:]}{done.stderr[-4000:]}")
        return json.loads(out.read_text(encoding="utf-8"))


def database_path() -> Path:
    """The model's live database."""
    return Path(_in_model_env("database")["database"])


def describe_data(database: Path) -> dict[str, Any]:
    """What a copy of the database holds, for a snapshot's manifest."""
    from contextlib import closing

    with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as conn:
        games, through = conn.execute("SELECT COUNT(*), MAX(date) FROM games WHERE home_score IS NOT NULL").fetchone()
        (shots,) = conn.execute("SELECT COUNT(*) FROM shots").fetchone()
        (predictions,) = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()
    return {"games_final": games, "through": through, "shots": shots, "predictions": predictions}


def evaluate(rerun: bool = False, database: Path | None = None, bundle: Path | None = None) -> Evaluation:
    """Backtest the model and its baselines and score them. Reads a stored backtest back when this
    exact version has one (seconds); otherwise runs it (minutes) and stores it, as `nhl report` does.
    `database`: score a copy of the data (a snapshot) instead of the live database. `bundle`: also
    write the model version's bundle.json into this folder."""
    args = ["evaluate"]
    if rerun:
        args.append("--rerun")
    if database is not None:
        args += ["--database", str(database)]
    if bundle is not None:
        args += ["--bundle", str(bundle)]
    raw = _in_model_env(*args)
    runs = [Run(r["name"], r["model_version"], r["changed"], r["pooled"],
                {int(s): scores for s, scores in r["by_season"].items()}, r["games"]) for r in raw["runs"]]
    return Evaluation(runs, raw["settings"], tuple(raw["seasons"]), raw["data_digest"], raw["report_markdown"],
                      raw["calibration_svg"], raw["current_season"], bundle)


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
