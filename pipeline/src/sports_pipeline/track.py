"""Experiment tracking: every training run of a model, logged to MLflow.

    uv run track nhl             # backtest the model and its baselines, log one run each
    uv run track nhl --register  # ...and register the model's bundle; promote it if it's the best yet
    uv run track nhl --from-snapshot --rerun   # reproduce: backtest from scratch on the versioned data snapshot
    uv run mlflow ui --backend-store-uri sqlite:///mlflow.db    # then open http://127.0.0.1:5000

What a run records, so any result can be traced back and rebuilt:
  params     the model's settings, the code version (model_version), a digest of the data and
             the hash of the DVC snapshot git points at (data_version)
  metrics    log loss, Brier score, accuracy, calibration error (ECE) and totals error, over all
             scored seasons and season by season
  artifacts  the backtest report, the calibration chart and the model bundle
  tags       which forecast it is (the model or a baseline) and what it changes

The registry keeps every registered bundle as a numbered version of one named model. The alias
`champion` points at the version in use: registering promotes the new version only if its log
loss beats the champion's, so a worse model is recorded but never takes over.

The store is local for now: runs in mlflow.db (SQLite), artifacts in mlartifacts/. Both move to
S3 when the pipeline moves to AWS.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from sports_pipeline import data, nhl

ROOT = Path(__file__).resolve().parents[2]  # pipeline/
TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
ARTIFACTS = (ROOT / "mlartifacts").as_uri()
CHAMPION = "champion"
PROMOTION_METRIC = "log_loss"  # lower is better; the win probability's proper score
MODELS = {nhl.NAME: nhl}


def _experiment(name: str) -> str:
    mlflow.set_tracking_uri(TRACKING_URI)
    found = mlflow.get_experiment_by_name(name)
    return found.experiment_id if found else mlflow.create_experiment(name, artifact_location=ARTIFACTS)


def _logged(experiment_id: str, model_version: str, forecast: str) -> bool:
    runs = mlflow.search_runs([experiment_id], output_format="list", filter_string=(
        f"tags.model_version = '{model_version}' and tags.forecast = '{forecast}' and attributes.status = 'FINISHED'"))
    return bool(runs)


def track(model, register: bool, rerun: bool, force: bool, from_snapshot: bool = False) -> None:
    experiment_id = _experiment(f"{model.NAME}-game-model")
    source = "live"
    if from_snapshot:
        # Reproduce on the versioned data: a scratch copy, so the snapshot itself is never written to.
        snapshot = data.snapshot_dir(model.NAME) / model.database_path().name
        if not snapshot.exists():
            raise SystemExit(f"no snapshot at {snapshot}: run `dvc pull` (or `uv run snapshot {model.NAME}`) first")
        with tempfile.TemporaryDirectory() as scratch:
            copy = Path(scratch) / snapshot.name
            shutil.copyfile(snapshot, copy)
            evaluation = model.evaluate(rerun=rerun, database=copy)
        source, register = "snapshot", False
    else:
        bundle_dir = Path(tempfile.mkdtemp(prefix='bundle-')) if register else None
        evaluation = model.evaluate(rerun=rerun, bundle=bundle_dir)
    version = data.data_version(model.NAME) or "none"
    main = next(r for r in evaluation.runs if not r.changed and r.model_version != "baseline")
    client = MlflowClient()
    for run in evaluation.runs:
        if not force and not from_snapshot and _logged(experiment_id, run.model_version, run.name):
            print(f"  already logged: {run.name} ({run.model_version})")
            continue
        with mlflow.start_run(experiment_id=experiment_id, run_name=run.name) as active:
            mlflow.set_tags({"forecast": run.name, "model_version": run.model_version, "sport": model.NAME,
                             "data_source": source, "data_version": version,
                             "kind": "model" if run is main else "baseline",
                             "changed": ", ".join(f"{k}={v}" for k, v in run.changed.items()) or "nothing"})
            settings = {**evaluation.settings, **run.changed}
            mlflow.log_params({k: str(v)[:500] for k, v in settings.items()})
            mlflow.log_params({"model_version": run.model_version, "data_digest": evaluation.data_digest,
                               "data_version": version, "data_source": source,
                               "seasons_scored": ", ".join(map(str, evaluation.seasons)), "games": run.games})
            mlflow.log_metrics(run.pooled)
            for season, scores in sorted(run.by_season.items()):
                mlflow.log_metrics({f"season_{name}": value for name, value in scores.items()}, step=season // 10000)
            if run is main:
                with tempfile.TemporaryDirectory() as tmp:
                    tmp = Path(tmp)
                    (tmp / "backtest_report.md").write_text(evaluation.report_markdown, encoding="utf-8")
                    (tmp / "backtest_calibration.svg").write_text(evaluation.calibration_svg, encoding="utf-8")
                    mlflow.log_artifacts(str(tmp), artifact_path="report")
                    if register:
                        bundle = evaluation.bundle
                        info = mlflow.pyfunc.log_model(
                            name="model", python_model=model.GameModel(), artifacts={"bundle": str(bundle)},
                            input_example=_example(), registered_model_name=model.REGISTERED_MODEL,
                            pip_requirements=["nhl-projections", "pandas", "numpy", "scipy"])
                        _promote(client, model.REGISTERED_MODEL, info.registered_model_version, run.pooled[PROMOTION_METRIC],
                                 run.model_version)
            print(f"  logged {run.name}: log loss {run.pooled['log_loss']:.4f}, ECE {run.pooled['ece']:.2%}"
                  f" ({active.info.run_id[:8]})")
    print(f"Tracked {model.NAME} {main.model_version} in {ROOT / 'mlflow.db'}")


def _example():
    import pandas as pd

    return pd.DataFrame({"lam_home": [3.1], "lam_away": [2.8]})


def _promote(client: MlflowClient, name: str, version: str | int, score: float, model_version: str) -> None:
    """Point `champion` at the new version if it beats the current champion (or there is none)."""
    client.set_model_version_tag(name, str(version), PROMOTION_METRIC, f"{score:.6f}")
    client.set_model_version_tag(name, str(version), "model_version", model_version)
    try:
        current = client.get_model_version_by_alias(name, CHAMPION)
    except mlflow.exceptions.MlflowException:
        current = None
    held = float(current.tags[PROMOTION_METRIC]) if current and PROMOTION_METRIC in current.tags else None
    if held is None or score < held:
        client.set_registered_model_alias(name, CHAMPION, str(version))
        print(f"  registered {name} v{version} and promoted it to {CHAMPION}"
              + ("" if held is None else f" ({PROMOTION_METRIC} {score:.4f} beats v{current.version}'s {held:.4f})"))
    else:
        print(f"  registered {name} v{version}; {CHAMPION} stays v{current.version}"
              f" ({PROMOTION_METRIC} {held:.4f} against {score:.4f})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=sorted(MODELS))
    parser.add_argument("--register", action="store_true", help="register the model's bundle; promote it if it's the best yet")
    parser.add_argument("--rerun", action="store_true", help="backtest again even if this model version is stored")
    parser.add_argument("--force", action="store_true", help="log runs again even if this version's are logged")
    parser.add_argument("--from-snapshot", action="store_true",
                        help="score the DVC data snapshot (data/<model>/) instead of the live database")
    args = parser.parse_args()
    track(MODELS[args.model], args.register, args.rerun, args.force, args.from_snapshot)


if __name__ == "__main__":
    main()
