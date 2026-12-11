"""Runs INSIDE the NHL model's own environment (models/nhl, its locked dependencies), started by
sports_pipeline.nhl. It imports only the model and the standard library, never the pipeline.

    python nhl_worker.py evaluate OUT.json [--rerun] [--database COPY.sqlite] [--bundle DIR]

Why a separate process: the model's results are only the model's when its code runs on the exact
library versions it is pinned to. The pipeline has its own dependencies (MLflow, DVC), which pull
in different versions; under them the backtest fails or, worse, could quietly differ.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

for _threads in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):  # as the model's own CLI does
    os.environ.setdefault(_threads, "1")

# Settings that say where things are or how they're shown, not what the model does.
NOT_MODEL_SETTINGS = ("paths", "ingest", "odds_source", "espn_odds", "odds_api", "betting", "daily", "power_rankings")
METRICS = ("log_loss", "brier", "accuracy", "ece", "totals_mae", "totals_bias")


def _flatten(values: dict, prefix: str = "") -> dict:
    flat = {}
    for key, value in values.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, dotted + "."))
        else:
            flat[dotted] = value
    return flat


def evaluate(rerun: bool, database: Path | None) -> dict:
    from core.config import PROJECT_ROOT, load_config, model_version
    from core.data import db, fit_cache
    from pipelines import backtest_report

    config = load_config(PROJECT_ROOT / "config" / "nhl.yaml")
    with closing(db.connect(database or config.path("paths.db"))) as conn:
        db.migrate(conn)
        result = backtest_report.run(conn, config, rerun=rerun)
        digests = fit_cache._data_digests(conn)
        (current,) = conn.execute("SELECT MAX(season) FROM games").fetchone()
    comparison = result.comparison
    runs = [{
        "name": name,
        "model_version": result.versions.get(name, "baseline"),
        "changed": dict(backtest_report.VARIANTS.get(name, {})),
        "pooled": {m: float(getattr(pooled, m)) for m in METRICS},
        "by_season": {str(int(s)): {m: float(getattr(scores, m)) for m in METRICS}
                      for s, scores in comparison.by_season[name].items()},
        "games": int(pooled.games),
    } for name, pooled in comparison.pooled.items()]
    return {
        "runs": runs,
        "model_version": model_version(config),
        "settings": _flatten({k: v for k, v in config.values.items() if k not in NOT_MODEL_SETTINGS}),
        "seasons": [int(s) for s in comparison.seasons],
        "data_digest": hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()[:12],
        "report_markdown": backtest_report.report_markdown(result),
        "calibration_svg": backtest_report.calibration_svg(result),
        "current_season": int(current),
        "database": str(config.path("paths.db")),
        "score_model": {"max_goals": config["score_model.max_goals"],
                        "empty_net_leads": list(config["score_model.empty_net_leads"])},
    }


def write_bundle(folder: Path, evaluation: dict) -> None:
    """The model version as one file: the current season's fitted parameters, the settings and
    the code version that fitted them."""
    database = Path(evaluation["database"])
    fits, season = database.parent / "fits", evaluation["current_season"]
    fitted = {}
    for kind in ("game_params", "calibration", "adjustment", "uncertainty_scale"):
        files = sorted(fits.glob(f"{kind}-{season}-*.json"), key=lambda p: p.stat().st_mtime)
        if files:  # the newest: the one fitted by the code and data in force
            fitted[kind] = json.loads(files[-1].read_text(encoding="utf-8"))
    for required in ("game_params", "calibration"):
        if required not in fitted:
            raise FileNotFoundError(f"no fitted {required} for {season} in {fits}: run `nhl daily` or `nhl report` first")
    with closing(sqlite3.connect(f"{database.as_uri()}?mode=ro", uri=True)) as conn:
        row = conn.execute("SELECT train_seasons, spec, coefficients, n_train FROM xg_models WHERE season = ?",
                           (season,)).fetchone()
    if row is not None:
        fitted["xg_model"] = {"train_seasons": row[0], "spec": json.loads(row[1]), "coefficients": json.loads(row[2]),
                              "n_train": row[3]}
    bundle = {"model": "nhl", "model_version": evaluation["model_version"], "season": season,
              "data_digest": evaluation["data_digest"], "score_model": evaluation["score_model"], "fitted": fitted,
              "settings": evaluation["settings"]}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "bundle.json").write_text(json.dumps(bundle, indent=1, default=str), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["evaluate", "database"])
    parser.add_argument("out", type=Path)
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--database", type=Path)
    parser.add_argument("--bundle", type=Path)
    args = parser.parse_args()
    if args.command == "database":
        from core.config import PROJECT_ROOT, load_config

        payload = {"database": str(load_config(PROJECT_ROOT / "config" / "nhl.yaml").path("paths.db"))}
    else:
        payload = evaluate(args.rerun, args.database)
        if args.bundle:
            write_bundle(args.bundle, payload)
    args.out.write_text(json.dumps(payload, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
