# Progress and handoff notes

Read this after `CLAUDE.md` (the build spec). It records where the build stands, how to get a
machine ready, and what the remaining phases need to know that the code does not say.
Update it at the end of every phase.

Last updated: 2026-09-30, after Phase 3.

## Status

| # | Phase | State | Tag | Acceptance evidence |
|---|---|---|---|---|
| 0 | Scaffold | done | `phase-0` | `uv run nhl --help` works, tests green |
| 1 | Ingest | done | `phase-1` | `nhl verify`: 30 of 30 acceptance checks pass |
| 2 | xG model | done | `phase-2` | beats a distance-only baseline on every held-out season; plot saved |
| 3 | Ratings and Poisson game model | done | `phase-3` | `nhl backtest` runs all 6,993 finished games end to end |
| 4 | Backtest metrics and baselines | **next** | | |
| 5-8 | Goalies and calibration, markets, season sim, daily pipeline | not started | | |

223 tests pass with `uv run pytest` (about 20 s; they need no network and no data).

## Setting up a machine

```bash
uv sync
uv run pytest
```

Data is not in git: `data/` (about 190 MB) and `outputs/` are ignored. Either copy the `data/`
folder from a machine that has it, or rebuild it. Run these in order, because xG needs shots and
the backtest needs xG:

| Command | What it does | Time |
|---|---|---|
| `uv run nhl ingest` | schedule, results, boxscores, play-by-play, shots; applies migrations | about 20 min the first time (10 requests/s cap), seconds after that (raw cache) |
| `uv run nhl verify` | Phase 1 acceptance checks against the official game list and boxscores | about 3 min |
| `uv run nhl xg` | fits the xG models, scores every shot, writes `outputs/xg_report.md` and `outputs/xg_calibration.svg` | about 1 min |
| `uv run nhl backtest` | walk-forward predictions into `predictions`, daily ratings into `ratings_history` | about 4 min |
| `uv run nhl model-version` | prints the git short hash plus config digest | instant |

`model_version` includes the git hash of HEAD, so every commit changes it, including a
documentation-only commit. The backtest stored on the first PC was run just before the Phase 3
commit and is labelled `a279ba4-dirty+2142e9fe`.

## Results so far

**Ingest (Phase 1).** Seasons 2021-22 to 2025-26: 6,993 finished games (1,401 / 1,400 / 1,400 /
1,398 / 1,394). 2026-27: 1,344 scheduled games, because the season is 84 games per team and
opened on 2026-09-29. Every result matches its boxscore and the league's official list.

**xG (Phase 2).** 605,509 unblocked shot attempts. Held-out log loss:

| Season scored | Trained on | xG model | Distance only | ECE |
|---|---|---:|---:|---:|
| 2022-23 | 2021-22 | 0.2257 | 0.2318 | 0.60% |
| 2023-24 | 2021-22 to 2022-23 | 0.2185 | 0.2254 | 0.70% |
| 2024-25 | 2021-22 to 2023-24 | 0.2168 | 0.2247 | 0.55% |
| 2025-26 | 2021-22 to 2024-25 | 0.2234 | 0.2309 | 0.66% |

**Backtest (Phase 3).** No goalie adjustment and no calibration yet.

| Season | Log loss | Accuracy | Naive: better points% to date | Oracle: better final points% |
|---|---:|---:|---:|---:|
| 2021-22 (burn-in) | 0.6588 | 62.8% | 61.0% | 64.8% |
| 2022-23 | 0.6631 | 59.0% | 60.5% | 62.9% |
| 2023-24 | 0.6636 | 59.5% | 57.6% | 61.2% |
| 2024-25 | 0.6669 | 59.3% | 54.9% | 60.0% |
| 2025-26 | 0.6799 | 55.8% | 53.1% | 59.8% |

These beat the spec's targets, so leakage was checked: real games re-predicted after wrecking
every row from their own day onward changed by at most 2e-15 (round-off), and accuracy never
exceeds the oracle, which cheats. The strong numbers follow how lopsided each season was.

## Decisions the spec does not spell out

**Data and time**
- Every timestamp is UTC text `YYYY-MM-DDTHH:MM:SSZ`, enforced by CHECK constraints, so string
  comparison is chronological. The database itself rejects a prediction whose `as_of` is not
  before puck drop, and `predictions` cannot be updated or deleted.
- `games` scores are the official final score (the shootout winner gets +1).
  `team_game_stats.goals` excludes shootout goals.
- `goalie_starts` rows with status `actual` are stamped at puck drop, so as-of queries cannot see
  them. A backtest that uses actual starters has to opt in, and must flag it as mild leakage.
- A snapshot is `(as_of, before_date)`: rows must come from games that started before `as_of`
  and were played on an earlier date than the predicted game (rule 2). A date's games are
  predicted 60 minutes before its first puck drop.

**xG**
- A game's xG comes from the model for its own season, fit only on earlier seasons. 2021-22 has
  no xG at all.
- Training seasons are weighted by recency (half-life 1 season) because shot recording drifts:
  rebounds scored 17.0% of the time in 2021-22 and 9.9% in 2025-26.
- Empty-net attempts and penalty shots are outside the model. Faceoffs do not start a "rush".
  Model terms seen on fewer than 200 training shots are dropped, which avoids perfect separation.
- `rush` has a negative coefficient. That is what the data says, not a bug.

**Ratings and game model**
- Goals are blended with 5v5 xG inside one Poisson fit: xG observations get weight 0.6 and their
  own intercept, so nothing is rescaled by hand. The rating target is regulation goals excluding
  empty-net goals.
- The preseason prior enters as 20 pseudo-games per team that decay like real games.
  `ratings.predecessors` carries ratings across team-id changes: Arizona 53, Utah HC 59,
  Utah Mammoth 68.
- The empty-net adjustment extends leads of 1, 2 and 3 goals, not just 1 as the spec says: 51% of
  empty-net goals come at 2- and 3-goal leads, and leaving them out shorts every expected total.
- Game-model parameters for a season (score correlation, empty-net rates, overtime logistic,
  shootout rate) are fit on all earlier seasons, using the means predicted for those games on
  their own game days. The first season uses neutral values from config.

**Tooling**
- `pyyaml` was added (the spec requires a YAML config) and `hatchling` is the build backend.
  No plotting library: charts are hand-written SVG in `core/eval/plots.py`.
- Beyond the spec's layout: `core/config.py`, `core/data/http.py`, `core/data/store.py`,
  `core/eval/plots.py`, `pipelines/cli.py`, and `shots.py`, `xg.py`, `game_model.py`, `verify.py`
  in `sports/nhl/`. Migration 0002 adds the `shots` and `xg_models` tables.

## Open items for the remaining phases

**Phase 4 (metrics and baselines)**
- Evaluate 2022-23 to 2025-26 only. 2021-22 is burn-in: no prior, no xG, neutral game parameters.
- The goals-only baseline is the same model with `ratings.xg_weight: 0`.
- 2022-23 accuracy (59.0%) is below the naive points%-to-date pick (60.5%). Look at the prior's
  strength (`ratings.prior_games`) and home ice before tuning anything else.
- `core/eval/metrics.py` has log loss and ECE; Brier score, accuracy and totals MAE are missing.
  `derived.expected_total` already gives the predicted total.

**Phase 5 (goalies, situational, calibration)**
- Take goalie goals and shots against from the `shots` table (`goalie_id` is the goalie in net),
  not from boxscore goalie lines. The boxscore undercounts a goalie's goals against in game
  2021020368.
- League-wide xG runs 1-5% above actual goals, and the most dangerous 5% of shots are predicted
  at 26% but score 20%. GSAx needs to be measured against a recentred xG.
- Travel across time zones needs the venue time zone. It is in the raw schedule JSON
  (`venueTimezone`) but not in the schema.

**Phase 6 (markets and betting)**
- `derived.py` has moneyline only. Puck line and totals are still to write, with hand-computed
  tests.

**Phase 7 (season simulation)**
- Never hardcode games per team: 82 through 2025-26, 84 from 2026-27.
- Neutral-site games (Global Series) still get home ice. The raw schedule JSON has `neutralSite`;
  the schema has no such column.
- `StandingsRules` and `PlayoffSpec` are minimal placeholders.

**Phase 8 (daily pipeline)**
- Predicting one game in a fresh process replays every earlier season to get the game-model
  parameters (about 4 minutes). Load those means from stored predictions instead.
- New games need `nhl ingest` then `nhl xg` before their shots count toward ratings.

**Performance, if it starts to matter**
- A backtest is about 1,100 rating fits: roughly 50 ms of Newton and 40 ms of snapshot SQL each.
  A partial index on goal rows in `shots` would cut the SQL.
- Warm starts make predictions depend on call order at the 1e-15 level. Compare predictions
  across processes with a tolerance, not bit equality.

## Working conventions

- One phase at a time. Stop at the end, run the acceptance checks, and report the four items from
  `CLAUDE.md` in under 20 lines.
- Commit only when asked. Each phase is committed on its own branch, fast-forwarded into `main`
  and tagged `phase-N`.
- If a result beats the spec's targets, check for leakage before calling it a success.
- On Windows, put multi-line Python in a script file; inline `python -c` breaks on PowerShell
  quoting. The "LF will be replaced by CRLF" warnings are harmless.
