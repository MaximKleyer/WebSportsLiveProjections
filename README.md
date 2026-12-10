# Sports Models

Sports projection models and the site that publishes them:
https://maximkleyer.github.io/WebSportsLiveProjections/

| Folder | What it is |
|---|---|
| [`web/`](web/) | The React/Vite site on GitHub Pages, its data (`web/public/data`), and the exporters that turn each model's output into that data (`web/scripts`). |
| [`desktop/`](desktop/) | A local app that runs the in-season models on a schedule and refreshes the site's data. |

The models themselves (NFL, college football, NHL, NBA, college basketball) live in their own
folders outside this repo. An MLB model and an automated pipeline for it on AWS are being added
here next.
