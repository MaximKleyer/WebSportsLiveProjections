# Pipeline

What runs around the models: experiment tracking and the model registry now; scheduled
retraining, promotion and monitoring as the later phases land. The pipeline packages and tracks a
model, and never changes it: the models keep their own code, tests and versions under `models/`.

## Experiment tracking (MLflow)

```
uv sync
uv run track nhl --register
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://127.0.0.1:5000
```

`track nhl` runs the NHL model's walk-forward backtest (every finished game predicted from what
was known before it) for the model and for its baselines, and logs one MLflow run each:

| Logged | What |
|---|---|
| Params | Every model setting, the code version (`model_version`: the last commit that changed the model, plus a digest of its settings) and a digest of the data |
| Metrics | Log loss, Brier score, accuracy, calibration error (ECE), totals error: over all scored seasons, and season by season |
| Artifacts | The backtest report, the calibration chart, and the model bundle |

Runs are keyed by model version, so tracking the same version twice logs nothing new.

## The registry and the champion

`--register` stores the model as a numbered version of `nhl-game-model`. A version is a bundle:
the parameters fitted for the current season (score model, win calibration, situational and
goalie coefficients, the expected-goals model), the settings, and the code version that fitted
them. Loaded back, it serves the game model's last stage: two teams' expected goals in; win
probability, overtime chance and expected total out.

The alias `champion` marks the version in use. A newly registered version takes it only if its
log loss beats the champion's; otherwise it is recorded and the champion stays.

```python
import mlflow
model = mlflow.pyfunc.load_model("models:/nhl-game-model@champion")
```

The store is local for now (`mlflow.db`, `mlartifacts/`, both out of git).

## Data versioning (DVC)

```
uv run snapshot nhl                         # copy the model's database, version it, push it
git add ../data/nhl.dvc && git commit       # record which snapshot this commit goes with
```

Git versions the code; the data is too big for git and changes daily, so DVC versions it. A
snapshot is a consistent copy of the model's database (SQLite's online backup, safe while the
model runs) with a small manifest. The copy goes to the DVC remote; git keeps only
`data/nhl.dvc`, a pointer holding the snapshot's hash. Every tracked run logs that hash as
`data_version`, next to the code version.

So a past result can be rebuilt from its git commit alone:

```
git checkout <commit>
dvc pull                                    # the data that commit points at
uv run track nhl --from-snapshot --rerun    # the backtest again, from scratch, on that data
```

Checked: the snapshot was deleted, pulled back from the remote, and backtested from scratch.
All five forecasts matched the original run to 15 decimal places.

## The model runs in its own environment

The pipeline never imports the model to train it. It starts the model's backtest as a separate
process inside the model's own locked environment (`uv run --project models/nhl`). The pipeline
needs MLflow and DVC, which pull in newer library versions than the model is pinned to; under
those the backtest fails. Results only count as the model's when its pinned versions produced them.
