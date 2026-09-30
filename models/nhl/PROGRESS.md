# Progress and handoff notes

Read this after `CLAUDE.md` (the build spec). It records where the build stands, how to get a
machine ready, and what the remaining phases need to know that the code does not say.
Update it at the end of every phase.

Last updated: 2026-09-30, after Phase 6.

## Status

| # | Phase | State | Tag | Acceptance evidence |
|---|---|---|---|---|
| 0 | Scaffold | done | `phase-0` | `uv run nhl --help` works, tests green |
| 1 | Ingest | done | `phase-1` | `nhl verify`: 30 of 30 acceptance checks pass |
| 2 | xG model | done | `phase-2` | beats a distance-only baseline on every held-out season; plot saved |
| 3 | Ratings and Poisson game model | done | `phase-3` | `nhl backtest` runs all 6,993 finished games end to end |
| 4 | Backtest metrics and baselines | done | `phase-4` | `nhl report` compares the model with both baselines; its log loss beats both in every season |
| 5 | Goalies, situational adjustments, Platt calibration | done | `phase-5` | `nhl report`: pooled log loss 0.6669 against 0.6684 for the Phase 3 model; pooled ECE 1.25% against the 3% target |
| 6 | Derived markets and betting layer | done | `phase-6` | puck line and totals sum to one by test, both sides computed separately; the edge, Kelly and CLV tests pass |
| 7 | Season simulation | **next** | | |
| 8 | Daily pipeline | not started | | |

514 tests pass with `uv run pytest` (about 70 s; they need no network and no data).

## Setting up a machine

```bash
uv sync
uv run pytest
```

Data is not in git: `data/` (about 300 MB, and 45 MB more for each commit a report is run on)
and `outputs/` are ignored. Either copy the `data/` folder from a machine that has it, or
rebuild it. Run these in order, because xG needs shots and the backtest needs xG:

| Command | What it does | Time |
|---|---|---|
| `uv run nhl ingest` | schedule, results, boxscores, play-by-play, shots; applies migrations | about 20 min the first time (10 requests/s cap), seconds after that (raw cache) |
| `uv run nhl verify` | Phase 1 acceptance checks against the official game list and boxscores | about 3 min |
| `uv run nhl xg` | fits the xG models, scores every shot, writes `outputs/xg_report.md` and `outputs/xg_calibration.svg` | about 1 min |
| `uv run nhl backtest` | walk-forward predictions; from a clean commit they go into `predictions`, with daily ratings in `ratings_history` | about 1 min |
| `uv run nhl report` | scores the model against four baselines (starters unknown, ratings only, goals only, always home), writes `outputs/backtest_report.md` and `outputs/backtest_calibration.svg` | seconds if the four backtests are stored, else about 2 min |
| `uv run nhl model-version` | prints the git short hash plus config digest | instant |
| `uv run nhl lines import FILE` | market lines from a CSV with the `market_lines` columns; marks closing lines of started games | seconds |
| `uv run nhl lines fetch` | current odds from The Odds API; needs `ODDS_API_KEY` in the environment | seconds |
| `uv run nhl bets --date D` | flags bets on D's games: stored predictions against the lines known when they were made | seconds |
| `uv run nhl settle` | grades bets on finished games, records closing prices and CLV, prints profit and mean CLV | seconds |

A database made before Phase 5 needs `uv run nhl ingest` once. It applies migrations 0003 and
0004 and fills `game_venues` from the cached schedule in under a minute. Without venues the
travel terms are all zero.

`model_version` includes the git hash of HEAD, so every commit changes it, including a
documentation-only commit. After a commit, run `uv run nhl report` once: it backtests the model
and its baselines, stores them under the new clean version (about 45 MB), and later runs read
them back. Backtests of uncommitted code are scored in memory and never stored. The backtest
stored on the first PC was run just before the Phase 3 commit and is labelled
`a279ba4-dirty+2142e9fe`.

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

**Metrics and baselines (Phase 4).** 2022-23 to 2025-26 pooled, 5,592 games, from `nhl report`:

| Forecast | Log loss | Brier | Accuracy | ECE (10 bins) | Totals MAE |
|---|---:|---:|---:|---:|---:|
| Model (xG weight 0.6) | 0.6684 | 0.2379 | 58.4% | 1.78% | 1.842 |
| Goals only (xG weight 0) | 0.6730 | 0.2402 | 57.3% | 2.48% | 1.851 |
| Always home | 0.6909 | 0.2489 | 53.5% | 2.06% | 1.862 |

The model has the lowest log loss, Brier score and totals MAE in all four seasons. Its pooled ECE
is at the noise floor: a perfectly calibrated forecast would show about 1.65% here. Per-season
win numbers are unchanged from Phase 3 (the model did not change). Totals run 0.055 goals low
overall and 0.157 low in 2025-26. These rows are the Phase 3 model; "goals only" now means the
Phase 5 model with xG weight 0, which scores 0.6722.

**Goalies, situation and calibration (Phase 5).** The same 5,592 games, from `nhl report`:

| Forecast | Log loss | Brier | Accuracy | ECE (10 bins) | Totals MAE |
|---|---:|---:|---:|---:|---:|
| Model | 0.6669 | 0.2373 | 58.5% | 1.25% | 1.841 |
| Model, starters unknown (no leak) | 0.6669 | 0.2373 | 58.2% | 2.02% | 1.842 |
| Ratings only (the Phase 3 model) | 0.6684 | 0.2379 | 58.4% | 1.78% | 1.842 |

| Season | Model | Ratings only |
|---|---:|---:|
| 2022-23 | 0.6614 | 0.6631 |
| 2023-24 | 0.6642 | 0.6636 |
| 2024-25 | 0.6630 | 0.6669 |
| 2025-26 | 0.6791 | 0.6799 |

What each part is worth, in pooled log loss (each row is its own backtest, run once for this
table and not part of `nhl report`):

| Variant | Log loss | Change from ratings only |
|---|---:|---:|
| Ratings only | 0.6684 | |
| Goalie adjustment only | 0.6681 | -0.0003 |
| Situational terms only | 0.6665 | -0.0019 |
| Goalie and situational | 0.6664 | -0.0020 |
| Goalie, situational and Platt on all earlier seasons (the model) | 0.6669 | -0.0015 |
| The same with Platt on the one season before | 0.6681 | -0.0003 |
| Platt alone, on all earlier seasons | 0.6686 | +0.0002 |

Almost all of the gain is rest: a team on a back-to-back scores about 5% less and allows about
5% more. The goalie adjustment adds 0.0003, and knowing which goalie starts adds nothing
measurable. Platt scaling costs log loss in every form tried, because the model it scales is
already calibrated to within noise; it is kept because the spec asks for it and it gives the
best pooled ECE. Totals now run 0.074 goals low.

These are at or a little better than the spec's targets, so leakage was checked again: three
real games (a 2026 playoff game, one from January 2026, one from October 2023) were re-predicted
after wrecking every row from their own day onward, up to 4,158 games. All three predictions
came back bit-identical, with starters unknown and with actual starters (sparing only the
game's own starter rows).

**Markets (Phase 6).** Model predictions on the same 5,592 games, from `nhl report`. No market
lines are stored for past games, so these check the probabilities, not betting results:

| Event | Predicted | Observed | ECE (10 bins) | ECE from noise alone |
|---|---:|---:|---:|---:|
| Home -1.5 covers | 34.0% | 32.5% | 1.64% | 1.56% |
| Away -1.5 covers | 28.0% | 27.3% | 1.37% | 1.48% |
| Over 5.5 | 55.6% | 57.0% | 1.53% | 1.66% |
| Over 6.5 | 44.1% | 45.7% | 2.16% | 1.66% |
| Overtime | 23.1% | 22.4% | 1.05% | 1.42% |

Before Phase 6 the model put overtime at 17% (it happens 22%); the tie inflation below fixed
that without moving the moneyline (log loss 0.6669 either way; pooled ECE 1.38%). Totals now
run 0.044 goals low, from 0.074: 0.026 of it is empty-net goals, which have been rising faster
than their fitted rates follow. So overs are priced 1.5 points short.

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
- Game-model parameters for a season (score correlation, tie inflation, empty-net rates,
  overtime logistic, shootout rate) are fit on all earlier seasons, using the means predicted
  for those games on their own game days. The first season uses neutral values from config.
- Tie inflation (Phase 6) is a Dixon-Coles-style adjustment: every level regulation score is
  scaled by a fitted factor (1.45 to 1.56 so far) and the Poisson means underneath are raised
  so that each team's expected goals stay its rating's (`score_dist.regulation_scores`, solved
  in closed form with Bessel functions). Correlation and tie inflation are fit together by
  maximum likelihood; the correlation drops from about 0.06 to 0.01-0.02 once ties are free
  to rise.

**Departures from the spec's wording that the user reviewed and kept (2026-09-30)**
- Platt scaling is fit on all earlier seasons, not only the season before (see Calibration).
- The goalie adjustment's size is a fitted coefficient, not face value (see Goalies).
- The goalie is measured against what the team's rating has absorbed, not against the team's
  average goalie outright (see Goalies).

**Goalies**
- A "shot" is a shot on goal. A goalie's rating is (rescaled xG faced - goals allowed) over
  (shots on goal faced + 1,500), from every game with xG before the snapshot, with no decay.
  Goals and shots come from the `shots` table (`goalie_id` is the goalie in net), not the
  boxscore, which undercounts a goalie's goals against in game 2021020368.
- Each season's xG is first rescaled by that season's league goals per xG as of the snapshot
  (0.95 to 0.99), so the league's goalies together save exactly what is expected.
- The adjustment is relative to what the team's rating has absorbed, where the spec says
  "relative to the team's average goalie". A rating is fit to goals and to xG at once, and a
  goalie moves only the goals, so about 48% of him reaches it (`goals_share`: each source counts
  by its weight times its mean; a test on the ratings fit confirms it). What is subtracted is
  that share of the goalies who were in net for the games behind the rating, weighted as the
  rating weights those games, plus the prior's part from last season. With goals-only ratings
  this is exactly the spec's formula.
- The goalie term is the share of expected goals the starter removes, so at face value its
  coefficient is -1. It is fit with the situational terms instead, under a prior centred on -1
  (sd 0.5). This was decided after a look at the scored seasons: there a Poisson fit gave
  -0.50 +/- 0.16, and an adjustment twice too big scores the same as none. The fit itself is
  walk-forward: -1 for 2022-23 (nothing to fit on), then -0.86, -0.43, -0.50.
  `goalie.coefficient_prior_sd: 0.0001` pins it back at face value.
- Starters: the latest confirmed one, else the latest projected one, read with
  `Snapshot.read_known` (facts stamped with when they became known; the game's own day is
  allowed). With none on record, `goalie.use_actual_starters` falls back to the goalie who did
  start. That is the one leak. `nhl backtest` and the report count the games it touched, and
  the report's "starters unknown" column is the same model without it. With the fallback off,
  or for a game not yet played, the team's recent mix of goalies stands in.

**Situational terms**
- Seven terms per scoring rate: the scoring team's and the opponent's back-to-back, rest (days
  off beyond one, capped at 3) and travel (hours of clock shift since the previous game, capped
  at 3), and whether the opposing starter also played yesterday.
- Travel compares venues by UTC offset minus the Eastern offset at puck drop, so a
  daylight-saving switch is not a trip. Venues are in `game_venues` (migration 0003, a table
  beyond the spec), which also holds `neutral_site` for Phase 7.
- Coefficients are fit on all earlier seasons: a Poisson regression of regulation goals with
  the ratings' mean as exposure, an intercept per side that is then dropped, and a normal prior
  on each coefficient (sd 0.05). Terms are centred on their mean over the fitted games, per
  side, so a typical game is not moved: the ratings were estimated on the usual mix of
  situations.
- The latest fit (for 2026-27): a back-to-back cuts a team's own scoring by about 4.7% and
  raises its opponent's by about 4.4%. Every other coefficient is under 1%.

**Calibration**
- Platt scaling is two parameters on logit(p), fit with scikit-learn on the uncalibrated win
  probabilities of all earlier seasons as predicted on their game days, the burn-in season
  included. The spec says "a held-out prior season only". `calibration.train_seasons: 1` does
  exactly that and scores 0.6681 against 0.6669: one season's intercept is mostly that
  season's home-ice luck (it swings from -0.13 to +0.09).
- The two parameters ride in the ScoreDist (`win_intercept`, `win_slope`), so
  `derived.p_home_win` is the calibrated moneyline everywhere and
  `derived.p_home_win_uncalibrated` is the raw one. A serialized ScoreDist grew by two floats;
  blobs written before still load.

**Markets and betting (Phase 6)**
- Every market reads the final score: a regulation tie ends k + 1 to k. `derived.final_scores`
  builds that distribution and applies the Platt calibration by scaling every home-win score by
  p_calibrated / p_uncalibrated and every away-win score by the complement's ratio: the smallest
  change that gives the calibrated moneyline, which keeps the puck line and totals consistent
  with it. `core.betting.markets` grades a bet at a final score; `derived.market_outcome` sums
  the distribution over the same grading, so a bet's probability and its settlement cannot
  disagree.
- A line's `line` is its own side's: home -1.5 and away +1.5 are one puck-line market, keyed by
  the home team's handicap. A book's two sides of a market at the same line make a pair; the
  no-vig probability comes from that pair only (multiplicative).
- Probabilities in edge and Kelly are of winning given the bet is decided, since a push returns
  the stake. A side is flagged when its edge is at least `betting.min_edge` and quarter-Kelly
  gives it a stake; at most one bet per game, market and side, the best expected return across
  books and lines. Stakes are `betting.bankroll` times the Kelly fraction (1.0: fractions of
  the bankroll). A prediction is flagged once.
- The quotes a bet is priced on are each side's latest before the prediction's as_of, read with
  `Snapshot.read_known`. The closing quote of a side is its last before puck drop
  (`lines.mark_closing`, run by `lines import`, `lines fetch` and `settle`); a closing flag from
  an import is kept.
- CLV is the bet's expected return if the closing no-vig probability is the truth:
  p_close x decimal odds - 1. p_close is the mean over every book whose closing quotes cover
  both sides at the bet's line; `closing_price` is the median closing price of the side. With no
  such book the CLV stays empty and `settle` tries again later.
- `predictions.p_home_pl` is home -1.5 (`betting.puck_line`). `p_over` and `total_line` stay
  empty until a prediction is made with a market total in hand (Phase 8).
- The Odds API client is optional: the key comes from `ODDS_API_KEY`, and errors are re-raised
  without the URL so the key never reaches a message or a log. Events are matched to games by
  team names (compared without accents, case or punctuation) and a start within
  `odds_api.match_window_minutes`. Its test uses events written in the documented v4 format,
  not a recorded response: there was no key to record one with.

**Evaluation**
- Only complete seasons after `backtest.burn_in_seasons` are scored. 2021-22 is burn-in and
  2026-27 is in progress, so both are predicted but left out of the report.
- "Always pick home" is scored as a forecast: every game gets the home win rate and the mean
  total of all earlier seasons. The other baselines are backtests of the model's config with
  a few settings changed (`backtest_report.VARIANTS`), so each has its own config digest:
  "starters unknown", "ratings only" (the Phase 3 model) and "goals only".
- ECE is judged on the scored seasons pooled, in `backtest.calibration_bins` (10) equal-count
  bins. The user decided this on 2026-09-30; it replaces "on a held-out season" wherever the
  spec's ECE < 0.03 target appears. One season is about 1,400 games, and in 10 bins a perfectly
  calibrated forecast shows an ECE of about 3.3% from sampling noise alone
  (`metrics.calibration_noise`, printed in the report), so no model could be held to 3% on one
  season. Pooled, that floor is about 1.65%. Per-season ECE is still reported.
- A backtest is stored only under a model_version that pins the code, a clean commit.
  `nhl report` reads such a version back (newest prediction per game) when its stored run is
  complete. Anything else is backtested and, from a dirty tree or without git, scored in
  memory and not stored. A stored run is about 7,000 rows and 7 MB; only the model's run also
  writes `ratings_history`.
- Backtests in one report share ratings fits when their ratings settings match
  (`RatingsCache`): the model, "starters unknown" and "ratings only" fit the ratings once.
- Totals are scored on the final score: `derived.expected_total` against
  `home_score + away_score`, so an overtime or shootout winner counts +1.
- Accuracy gives half credit to a prediction of exactly 50%.

**Tooling**
- `pyyaml` was added (the spec requires a YAML config) and `hatchling` is the build backend.
  No plotting library: charts are hand-written SVG in `core/eval/plots.py`.
- Beyond the spec's layout: `core/config.py`, `core/data/http.py`, `core/data/store.py`,
  `core/eval/plots.py`, `core/eval/report.py`, `core/game_model/adjustments.py`,
  `pipelines/cli.py`, `pipelines/backtest_report.py`, and `shots.py`, `xg.py`, `game_model.py`,
  `goalies.py`, `verify.py` in `sports/nhl/`. Tables beyond the spec: `shots` and `xg_models`
  (migration 0002) and `game_venues` (0003). Migration 0004 adds an index on goal rows.

## Open items for the remaining phases

**Left open by Phase 5 (no phase owns these yet)**
- Platt scaling is not earning its keep. Against no calibration (0.6664) every form tried
  costs log loss: all earlier seasons 0.6669 (the model), slope only on all earlier seasons
  0.6665, the season before 0.6681. Pooled ECE is 1.25%, 1.43% and 1.93% for those three and
  1.61% uncalibrated, against a noise floor of 1.64%: only the one-season fit is measurably
  off. Scaling should pay for itself as seasons accumulate. If it does not, slope-only scaling
  (not in the code) is the cheap fallback.
- The goalie adjustment is small (0.0003 of log loss) and the starter's identity adds nothing
  over the team's goalie mix. Shrunk GSAx is a weak predictor: its fitted coefficient is half
  of face value. Decay of old seasons, or a recalibrated xG under it (the most dangerous 5% of
  shots are predicted at 26% and score 20%), are the untried levers.
- 2023-24 is the one season the model loses to the ratings alone (0.6642 against 0.6636), and
  playoff games still score worse than regular-season ones (0.684 against 0.666, 344 games).
  Both are inside the noise.
- The ratings settings were checked in Phase 4 and left alone. One-at-a-time changes moved
  pooled log loss by at most 0.0006 either way: `prior_games` 10 or 40, `prior_regression` 0.3
  or 0.7, `half_life_games` 20 or 45, `xg_weight` 0.8. Only lowering `xg_weight` clearly hurts.
  Tuning these, the goalie prior or the coefficient priors on the four scored seasons would be
  selecting on the test set.

**Left open by Phase 6**
- No market lines exist for past games, so neither CLV nor ROI has been measured. The CSV
  importer takes historical odds in the `market_lines` format; with them, `nhl bets` over past
  dates and `nhl settle` would give both from the stored backtest predictions.
- Totals run 0.044 goals low. Empty-net goals are 0.026 of it: they rose from 0.33 a game in
  2022-23 to about 0.40 in 2024-26, and their rates are plain frequencies over all earlier
  seasons. Weighting recent seasons more, or fitting the rates as-of within the season, are the
  options.

**Phase 7 (season simulation)**
- Never hardcode games per team: 82 through 2025-26, 84 from 2026-27.
- Neutral-site games (Global Series, 34 in the data) still get home ice.
  `game_venues.neutral_site` is there now; nothing reads it yet.
- `StandingsRules` and `PlayoffSpec` are minimal placeholders.
- A simulated game needs regulation and overtime outcomes that agree with the calibrated
  moneyline: take them from `derived.final_scores` (and its overtime split), not the raw matrix.

**Phase 8 (daily pipeline)**
- Predicting one game in a fresh process replays every earlier season for the adjustment
  coefficients, game-model parameters and calibration (about 45 seconds for a 2026-27 game).
  Load them from stored predictions, or store the fitted parameters.
- New games need `nhl ingest` then `nhl xg` before their shots count toward ratings and goalies.
- The pieces exist: `lines fetch` (or `lines import`), then predictions stored with
  `total_line` and `p_over` from the market total known at the time, then `bets`, and `settle`
  the next day.
- Projected and confirmed starters go into `goalie_starts` with the time they were announced;
  the adapter already prefers them. The spec's starter-uncertainty mode (mix the two most
  likely starters) is not built: an unknown starter is the team's recent mix.

**Performance, if it starts to matter**
- A full-model backtest takes about 40 s: some 1,100 rating fits at roughly 5 ms of Newton and
  8 ms of snapshot SQL each (migration 0004's index cut the SQL from 33 ms), then the goalie
  state, about 10 ms per game day in pandas.
- Warm starts make predictions depend on call order at the 1e-15 level. Compare predictions
  across processes with a tolerance, not bit equality.

## Working conventions

- One phase at a time. Stop at the end, run the acceptance checks, and report the four items from
  `CLAUDE.md` in under 20 lines.
- Commit only when asked. Each phase is committed on its own branch, fast-forwarded into `main`
  and tagged `phase-N`.
- If a result beats the spec's targets, check for leakage before calling it a success.
- On Windows, put multi-line Python in a script file; inline `python -c` breaks on PowerShell
  quoting, and a bash heredoc loses a level of backslashes. The "LF will be replaced by CRLF"
  warnings are harmless.
