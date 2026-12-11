# Sports Models

Sports projection models and the site that publishes them:
https://maximkleyer.github.io/WebSportsLiveProjections/

| Folder | What it is |
|---|---|
| [`web/`](web/) | The React/Vite site on GitHub Pages, its data (`web/public/data`), and the exporters that turn each model's output into that data (`web/scripts`). |
| [`models/nhl/`](models/nhl/) | The NHL model: ingest, expected goals, ratings, game model, season simulation, daily predictions. The pilot for the automated pipeline. |
| [`pipeline/`](pipeline/) | Experiment tracking and the model registry (MLflow), data snapshots (DVC); retraining, promotion and monitoring to come. |
| [`data/`](data/) | DVC pointer files: which data snapshot each commit goes with. The data itself lives in the DVC remote. |
| [`desktop/`](desktop/) | A local app that runs the in-season models on a schedule and refreshes the site's data. |

The other models (NFL, college football, NBA, college basketball) live in their own folders
outside this repo. An automated pipeline on AWS is being built around the NHL model: tracked
experiments, versioned data, scheduled retraining and monitoring.
