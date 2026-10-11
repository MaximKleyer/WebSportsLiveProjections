# Progress and handoff notes

Read this after `CLAUDE.md` (the build spec). It records where the build stands, how to get a
machine ready, and what anyone changing it needs to know that the code does not say.
Update it with every change of substance.

Last updated: 2026-10-08: live odds come from ESPN's public scoreboard by default (free, no key;
`odds_source`), The Odds API is the option that spends credits (Decisions, Betting). Before that,
2026-10-02: power rankings (`nhl power`), and speed: commands start in half a
second and keep season-level fits between runs (Open items, Speed). Before that, 2026-10-01: the totals fix
(empty-net goals), The Odds API usage indicator, and the plan for backtesting bets on past
seasons (Next, below).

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
| 7 | Season simulation | done | `phase-7` | `nhl standings --check`: 45 of 45 acceptance checks pass on 2021-22 to 2025-26; points totals and every tiebreak step unit-tested; a finished season fed its results reproduces NHL.com's standings in every simulated season |
| 8 | Daily pipeline | done | `phase-8` | `nhl daily` pulls games, goalie lists, starters and lines, predicts the day's games, flags bets and writes `outputs/daily/`; run live for 2026-09-30, and end to end offline by test |

690 tests pass with `uv run pytest` (about 140 s; they need no network and no data). One of them,
the win bar's colours, needs a colour terminal: it fails where NO_COLOR is set.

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
| `uv run nhl lines fetch` | current odds from the `odds_source`: ESPN's scoreboard for the next game day (free), or The Odds API (needs `ODDS_API_KEY`; prints the credits used and left) | seconds |
| `uv run nhl lines usage` | The Odds API credits used and left this quota month, and the calls a day that leaves; costs no credit | seconds |
| `uv run nhl bets --date D` | flags bets on D's games: stored predictions against the lines known when they were made | seconds |
| `uv run nhl settle` | grades bets on finished games, records closing prices and CLV, prints profit and mean CLV | seconds |
| `uv run nhl simulate [--date D]` | season and playoff odds: plays the season out 10,000 times from D (default today); prints each team's projected record and points; writes `outputs/season_sim.md` and `.csv` | about 20 s, 1-2 min after a change (see Speed) |
| `uv run nhl simulate --backtest` | the simulation walk-forward on every complete season: fixed ratings, the posterior, the fitted scale; writes `outputs/season_sim_backtest.md` | about 5 min |
| `uv run nhl standings [--date D]` | standings from results, ranked by the NHL tiebreakers | seconds |
| `uv run nhl power [--date D]` | power rankings: overall, offense, defense and goalies as the model rates each team, with 5v5 play, power play, penalty kill and discipline, each 0-100, and the numbers behind them; writes `outputs/power_rankings.md` and `.csv` | about 5 s, 2 min after a change |
| `uv run nhl daily [--date D]` | the day's pipeline: pulls the season's games and results (then xG), each team's goalies and live odds, predicts D's games not yet started, flags bets, settles finished ones, writes `outputs/daily/D.md` and CSVs; `--starters F` and `--lines F` import CSVs first, `--offline` skips the network; D defaults to the next game day; new games' xG come from the stored models | about 20 s, 2-4 min after a change |
| `uv run nhl starters import FILE` | projected and confirmed starters from a CSV: `game_id,side,goalie_id,status,snapshot_ts` | seconds |
| `uv run nhl standings --check` | Phase 7 acceptance: each finished season's standings and playoff bracket, rebuilt from its results, against NHL.com's (fetches the standings calendar; standings are cached) | seconds |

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

**Season simulation (Phase 7).** `nhl standings --check` rebuilds each finished season's
standings and bracket from its games and compares them with NHL.com's final standings and the
playoff games played: every team's record (GP, W, L, OTL, points, RW, ROW, GF, GA), its place in
its division, conference, the league and the wild-card race, the 16 playoff clubs, all 15 series
pairings of each postseason (given who won), which club had home ice in each, and that it hosted
games 1, 2, 5 and 7 (433 of 433 playoff games). 45 of 45 acceptance checks pass. The first run
failed on one team: see the Rule 84 decision below. Fed 2025-26's results (from 2026-04-17), all
2,000 simulated seasons have NHL.com's points for every team and its 16 playoff clubs.

Walk-forward calibration, from `nhl simulate --backtest`: 2023-24 to 2025-26 (the seasons with
an earlier season to fit the uncertainty scale on), each simulated 2,000 times from its first
game day and after 25%, 50% and 75% of its games, 384 team-moments in all. A calibrated 10-90%
band misses 20% of final points.

| Rating uncertainty | Final points outside the 10-90% band | Playoffs: Brier | Log loss |
|---|---:|---:|---:|
| None (ratings fixed) | 31.5% | 0.1362 | 0.4067 |
| The posterior as it is (CLAUDE.md) | 9.6% | 0.1346 | 0.4083 |
| The posterior, scaled by the fitted factor (0.68, 0.60, 0.58) | 17.7% | 0.1331 | 0.3998 |

The projected points themselves do not depend on the scale: they miss by 12.4 points (RMSE) from
the first game day, 9.4, 6.8 and 4.3 later. The report also has 2022-23, which has no earlier
season to fit on and so gets the posterior as it is. The scale fitted for 2026-27 is 0.61.

Game-level metrics moved by the neutral-site change only: pooled log loss 0.6671 (0.6669 in
Phase 6), ECE 1.41% (1.38%), accuracy 58.5%, totals MAE 1.841. The listed home team won 15 of
the 24 scored neutral-site games, so taking its home ice away cost a little, by chance.

**Daily pipeline (Phase 8).** `nhl daily` ran live on 2026-09-30 at 22:03 UTC, against a copy of
the database: it ingested 2026-27, listed each team's goalies from NHL.com and predicted the
day's three games (Philadelphia 51% against Pittsburgh, Toronto 42% against the Islanders,
Colorado 60% against Los Angeles) in 80 seconds, season odds included. With no odds key there
were no lines; a made-up lines file run through the same pipeline flagged four bets and priced
two totals. The likely-starter mode leaves the backtest where it was: "starters unknown"
scores 0.6671 against 0.6671 with the recent mix (ECE 1.96% against 1.85%). The fitted
back-to-back rate is about 0.1: the goalie who started a back-to-back's first game started the
second 9.5% of the time in 2021-26.

**Totals fix (2026-10-01).** Splitting the totals bias into its parts on the stored backtest
showed regulation goals unbiased (+0.006 a game) and overtime close (+0.007): it was empty-net
goals, predicted 0.310 a game against 0.369. The model had only one empty-net goal a game, only
at leads 1-3, and none in games level in other goals. Now it adds one or two at leads 0-4 (see
the decision under Ratings and game model). Same games, same walk-forward:

| | Before | After | Observed |
|---|---:|---:|---:|
| Totals bias (goals a game) | -0.044 | -0.010 | |
| Over 5.5 (ECE) | 55.6% (1.60%) | 55.8% (1.34%) | 57.0% |
| Over 6.5 (ECE) | 44.1% (2.09%) | 45.0% (1.70%) | 45.7% |
| Overtime (ECE) | 23.1% (0.99%) | 22.2% (0.91%) | 22.4% |
| Win log loss, Brier, ECE | 0.6671, 0.2374, 1.41% | the same, to the digit | |

Totals MAE went from 1.841 to 1.842: a mean nearer the truth costs MAE when totals skew high.
The -1.5 puck lines got 0.2 points dearer, where they were already high (see Open items).

## Next: backtest the betting on past seasons (historical odds)

The spec's last target, positive CLV on flagged bets, is unmeasured: no lines exist for past
games. The stored walk-forward predictions can be bet against historical lines to measure ROI
and CLV over 2022-23 to 2025-26 now, instead of waiting a season. What exists: the CSV importer
(`nhl lines import`, the `market_lines` columns), `nhl bets --date D` (flags bets on stored
predictions against the lines known when they were made, through `Snapshot.read_known`),
`nhl settle` (grades bets, marks closing lines, records CLV), and a parser of The Odds API's
event list (`odds_api.market_lines`).

Data. The Odds API's historical endpoint, `/v4/historical/sports/icehockey_nhl/odds?date=...`,
returns the same event list (in `data`, with the snapshot's `timestamp`), so the parser works
as it is. It is on paid plans only, costs 10 credits per market per region a request (30 for
our three), and has snapshots back to June 2020, every 5 minutes since September 2022. Any other
archive works too once converted to the `market_lines` CSV, with game ids from `games` and an
honest `snapshot_ts` for each quote (when it was the price, not when it was downloaded).

To build (about 1,000-1,100 snapshots a season):
1. `nhl lines history --season S`: for each game day, a snapshot at the predictions' as-of time
   (`backtest.as_of_lead_minutes` before the day's first puck drop), the lines the bets are
   priced on; and one just before each distinct puck drop, the closing lines for CLV. Store
   through `market_lines.store` and `mark_closing`. Print the credits it will spend and ask
   first: all four seasons are about 129,000 credits for three markets, 43,000 for the
   moneyline alone.
2. `nhl bets --season S` (or a date range): flag bets on every game day of a season.
3. `nhl settle`, then a betting section in the report: ROI and mean CLV by market, by edge
   bucket and by season, with the number of bets.
4. Run it twice: with the model's stored predictions and with "starters unknown"
   (`goalie.use_actual_starters: false` in a copy of the config, so `model_version` picks that
   stored run). The model's own backtest knows the starter at puck drop, a mild leak that
   could flatter its edges; the starters-unknown run is the honest one. Its stored version must
   exist: run `nhl report` from the commit first.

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
- The empty-net adjustment extends leads of 0 to 4 goals in other goals, by one empty-net goal or
  two, not just 1 -> 2 as the spec says (since 2026-10-01; before, one goal at leads 1-3). In
  2021-26 a leader extended 2- and 3-goal leads 67% and 32% of the time, an extended 1-goal lead
  averaged 1.17 empty-net goals, and 4% of games level in other goals were decided in regulation
  by an empty-netter: one goal at leads 1-3 reached 88% of the empty-net goals, the new shift
  reaches 99.8%. A level score's empty-net goals go to the home team with its overtime chance, so
  the moneyline is exactly what it was without them (`score_distribution`, tested): only totals,
  margins and overtime move. The rates are plain frequencies over all earlier seasons; weighting
  recent seasons or updating them within a season changed the bias by under 0.002 a game in a
  check on 2022-26, so neither is in.
- Game-model parameters for a season (score correlation, tie inflation, empty-net rates,
  overtime logistic, shootout rate) are fit on all earlier seasons, using the means predicted
  for those games on their own game days. The first season uses neutral values from config.
- A game at a neutral site (`game_venues.neutral_site`: the Global Series, 27 games in 2021-26 and
  7 in 2026-27) has no home ice: neither team counts as at home in the ratings fit, and its
  prediction leaves the home term out (Phase 7).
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
- The season simulation draws each rating from its posterior with the spread scaled by a factor
  fit on earlier seasons, where the spec says "with its posterior uncertainty" (Phase 7). As it
  is, the posterior is about twice too wide: final points land outside their 10-90% band 10% of
  the time, not 20%, and its playoff odds score about as well as with no uncertainty at all
  (Brier 0.1346 against 0.1362, log loss 0.4083 against 0.4067), where the fitted scale gives
  0.1331 and 0.3998 (see Results and Season simulation). `season_sim.uncertainty_scale: 1` is
  the spec's version.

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
  or for a game not yet played, the team's likeliest starters stand in (Phase 8, below).
- Likely starters (`goalie.likely_starters: 2`, CLAUDE.md's starter-uncertainty mode): each
  goalie's usual share of the team's starts (its net shares, last season's counting as the
  ratings' prior does), limited to the goalies NHL.com lists for the team when a list is known
  (`goalie_rosters`), a goalie new to the team bringing his share on his old one. On the second
  night of a back-to-back, the goalie who started the first starts again at the rate fit on
  earlier seasons (0.095 for 2026-27). The two likeliest, renormalized, are mixed in the scoring
  rate: the goalie term is their chance-weighted edge, and the goalie back-to-back term the
  chance that the starter played the night before. The spec says the mode "mixes the two most
  likely starters"; mixing their score distributions instead would differ by far less than the
  goalie effect itself, which is small. `goalie.likely_starters: 0` brings back the team's
  recent mix of goalies.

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
  the bankroll). A game is bet on once per model_version: a later prediction of it, which
  `nhl daily` can make, adds no bets once any exist.
- The quotes a bet is priced on are each side's latest before the prediction's as_of, read with
  `Snapshot.read_known`. The closing quote of a side is its last before puck drop
  (`lines.mark_closing`, run by `lines import`, `lines fetch` and `settle`); a closing flag from
  an import is kept.
- CLV is the bet's expected return if the closing no-vig probability is the truth:
  p_close x decimal odds - 1. p_close is the mean over every book whose closing quotes cover
  both sides at the bet's line; `closing_price` is the median closing price of the side. With no
  such book the CLV stays empty and `settle` tries again later.
- `predictions.p_home_pl` is home -1.5 (`betting.puck_line`). `total_line` is the market's main
  total known when the prediction was made (`lines.main_total`: the line the most books price
  both sides of, then the one nearest even) and `p_over` is P(total above it), a push being
  neither; both are empty without a two-sided total, and in backtests.
- The Odds API client is optional: the key comes from `ODDS_API_KEY`, and errors are re-raised
  without the URL so the key never reaches a message or a log. Events are matched to games by
  team names (compared without accents, case or punctuation) and a start within
  `odds_api.match_window_minutes`. Its test uses events written in the documented v4 format,
  not a recorded response: there was no key to record one with.
- Usage (2026-10-01): every response reports the account's credits (x-requests-used,
  -remaining, -last). `nhl daily` and `nhl lines fetch` print the calls the run made and what
  they cost, where the account stands in its quota month, and how many more odds requests that
  leaves a day until the reset: green while at least one a day is left, yellow below that, red
  when none is; the daily report says it in a sentence. `nhl lines usage` reads it from the
  sports list, which costs nothing. An odds request costs one credit per market per region (3
  as configured); the free plan has 500 a month. The API does not say when the quota resets, so
  `odds_api.quota_reset_day` (the 1st) does.
- The key belongs in the environment only (`setx ODDS_API_KEY "..."` on Windows, then a new
  terminal). `API_KEY_VARIABLE` in `core/betting/odds_api.py` is the variable's name, not the key.
- Live odds come from `odds_source` (2026-10-08): `espn` by default, `the_odds_api` to spend
  credits. ESPN's public scoreboard (`espn_odds.base_url`, no key, nothing to pay) shows one
  book's lines on each game it lists - DraftKings in 2026-27: moneyline, puck line and total, at
  the opening and current price. `core/betting/espn_odds.py` reads the scoreboard of the day being
  predicted and returns each game with odds as an Odds API v4 event with that one bookmaker, so
  `odds_api.market_lines` matches and stores it exactly as before (team names and start within
  the match window; the book key is `draftkings`, as The Odds API names it). ESPN gives no
  update time, so a quote is stamped when it was fetched; a game's odds leave the scoreboard at
  puck drop, so the last pull before then is its closing quote. One book is enough: edges and CLV
  are taken book by book, without a consensus. Checked live on 2026-10-08: all ten of the day's
  games matched, 60 quotes. Its tests use a scoreboard event cut down from a real response.

**Standings and playoff format (Phase 7)**
- Sources are cited in `sports/nhl/tiebreakers.py`: NHL.com's tie-breaking procedure and playoff
  format pages, and the league's 2019-20 procedure document.
- Clubs are ranked by points, then: fewer games played, RW, ROW, W, points in games among the
  tied clubs, goal differential, goals for. CLAUDE.md says "points %" first; NHL.com ranks by
  points and breaks ties by games played, the same at season's end. NHL.com's mid-season
  standings (checked on two dates) put more points above a better points percentage.
- Each step applies only among the clubs still level after the earlier ones, and never restarts
  (the 2019-20 document: "among two or more Clubs having equal priority under..."). This matters
  only for head-to-head: three clubs level through W compare points shares among all three; two
  of them still level go on to goal differential, not to their own head-to-head games.
- Head-to-head leaves out the odd game ("the first game played in the city that has the extra
  game"); a neutral-site game belongs to the listed home team's city. A club with no counted game
  against the others (possible only early in a season) makes the step separate nobody.
- Rule 84: a club that pulls its goalie in overtime and concedes into the empty net forfeits its
  overtime-loss point, and the league records a regulation loss. The check found the one case
  since 2021-22: Minnesota's 1-2 loss to Vegas on 2024-03-30 (game 2023021166), 87 points on
  NHL.com against 88 before the rule was in. The adapter marks overtime games won by an
  empty-net goal (`forfeit`). The rule's exception, a goalie pulled for a delayed penalty, needs
  an own goal and cannot be told apart in the data; simulated games never forfeit.
- Clubs level after every step: a random draw in a simulated season; an error in the check.
- Playoffs: the division winner with the better record meets the lesser wild card. In rounds 1-2
  home ice goes by placing: a division's top three above the wild cards (Ottawa, 98 points,
  hosted the wild-card Rangers, 102, in 2017). In rounds 3-4 it goes by the better record, by the
  same tiebreakers between the two clubs. The club with home ice hosts games 1, 2, 5 and 7.

**Season simulation (Phase 7)**
- `nhl simulate --date D` plays the season out from the snapshot `Snapshot.before_day(D)`: lead
  minutes before D's first puck drop, or the end of D if it has no games. Results come only from
  games inside it. The rest of the schedule is read with `Snapshot.read_fixtures`, which lets
  future fixtures through but fails if any of them carries a result.
- Games still to play: starters unknown (each team's recent mix of goalies, never the goalie who
  did start; the likely-starter rule needs last night's starter, which is unknown for games
  further out) and situational terms from the schedule (rest and travel since the team's previous
  game on it, played or not). A playoff game between any two teams gets the goalie terms only.
- Each simulated season draws every rating once: intercept, home ice, offense and defense of
  every team, jointly, from the Laplace posterior of the ratings fit at the snapshot (the inverse
  Hessian of its weighted likelihood, prior pseudo-games included: `ratings_posterior`), its
  spread scaled as below. Draws keep offense and defense summing to zero.
- The scale (`season_sim.uncertainty_scale: fitted`) is fit on every complete season before the
  one simulated, after the burn-in, at the first game day and after 25%, 50% and 75% of its
  games: 1,000 simulated seasons with the ratings fixed and 1,000 with the full posterior (the
  same random numbers), and the method of moments on how far final points strayed from the
  simulated means (`fit_uncertainty_scale`). 2022-23 has nothing earlier and gets 1. The likely
  reasons the posterior is too wide, not tested: the preseason prior counts as 20 games of
  evidence, and xG enters the likelihood as Poisson counts, which overstates how noisy it is.
- Game results come from `derived.result_probabilities`: the calibrated final-score distribution
  split by how the game ended (regulation, overtime, shootout: ROW needs it), with the shootout
  share `1 - ot_decided` and home shootout wins `shootout_home` from the game parameters. The
  distributions are computed once on a grid of log means (step 0.04) and sampled with bilinear
  weights through alias tables (`ResultGrid`); playoff win probabilities are interpolated the same
  way (`WinGrid`, within 2e-4 of the model by test). A series is decided by its exact odds under
  2-2-1-1-1 (`series_win_probability`), from its current score when it is under way.
- Every simulated season has its own random stream from `season_sim.seed`: a season's result does
  not depend on how many are simulated, and a rerun gives the same odds.
- Titles reported: each division, the best record in each conference and in the league
  (Presidents' Trophy), and each playoff round.
- The projected record (2026-10-01) is the mean final W, L and OTL in whole games: wins and
  overtime losses rounded, losses the rest of the schedule, so it adds up to the season's games
  and its points come within 1.5 of the mean points. Rounding each of the three need not add
  up (46.6-28.6-8.8 would be 47-29-9, 85 games). The means are in `season_sim.csv`
  (`wins_mean`, `losses_mean`, `ot_losses_mean`).
- `scipy.stats.poisson.pmf` was the bulk of building a score distribution; `score_dist` now calls
  the same formula directly (bit-identical, 14 times faster).

**Daily pipeline (Phase 8)**
- `nhl daily --date D` pulls (the current season from the NHL API, xG for finished games that
  lack it, each team's goalies from the page of D's games, a starters CSV, a lines CSV, The
  Odds API's odds when `ODDS_API_KEY` is set), marks closing lines and settles finished bets,
  then predicts every game of D that has not started, flags bets and writes
  `outputs/daily/D.md`, `D_predictions.csv` and `D_bets.csv`. D defaults to the date of the
  next game to start. It also prints each game: the expected final score, win probabilities with their
  fair odds, the favourite's -1.5, the expected total and P(over) at `daily.total_lines` (5.5
  and 6.5, priced whether or not lines are known), then the market's numbers when they are; then
  the starting goalies, the bets and the record (see Terminal output).
- The predictions are made as of the moment the pull finished, at least a second after the last
  goalie list fetched, so they see everything pulled. A game that has started is never
  predicted: its actual starter may be on record by then, which would be the backtest's leak.
- The NHL publishes no starter before puck drop. Announced starters come from a CSV
  (`sports.nhl.starters`: `game_id,side,goalie_id,status,snapshot_ts`); the adapter uses the
  latest confirmed, else projected, known before the prediction. What NHL.com does publish is
  each team's goalies on the page of a coming game: stored as `goalie_rosters` when fetched,
  and used for the likely starters. That is how the model knows, today, that Woll now plays
  for Philadelphia and Bobrovsky for Toronto.
- Predictions are stored whatever the model_version; the report says when the code had
  uncommitted changes. Run from a clean commit for predictions and bets to keep.
- The day's season odds (`season_run.run`) share the predictions' adapter, so the earlier
  seasons are replayed once.
- xG for the games played since the last run (`xg.bring_up_to_date`, 2026-10-11): season S's
  model is fit only on seasons before S, so new games change no model, and the stored
  coefficients score just the shots without xG - the whole season's matrix, as `nhl xg` scores
  it, so every shot and per-game sum is bit-identical to a full refit (checked on 2026-10's
  database: 612,345 shots, 14,152 team-games, 15,046 goalie-games). Anything that could change
  a model - a new season, an edited earlier season, another spec, another commit or uncommitted
  code - refits them all, as `nhl xg`. The goalie sums now read shots by game, not by goalie
  (192 s -> 0.5 s, same sums). xG after a night of games (1,131 new shots): a full refit 404 s
  -> 3.7 s; a full refit itself, now 70 s.

**Power rankings (2026-10-02)**
- `nhl power` shows how the model sees each team (`NhlAdapter.team_strengths`), against a
  league-average opponent at a neutral site, in log goals: offense (its rating), defense (its
  rating less the goaltending the rating has absorbed, at the fitted goalie coefficient) and
  goalies (its likeliest starters' shrunk GSAx per shot, at that coefficient, over league goals
  per shot). The three add up to the overall rating: exactly the scoring and conceding rates a
  game starts from before its situation moves them. Win % vs avg is the score model's chance of
  beating an average team, calibrated, averaged over who is listed at home.
- Context the model does not use: 5v5 xG share, power play %, penalty kill %, and times
  shorthanded a game. Each counts some league-average games before the team's own, fit rather
  than set: n (1 - R) / R, with R the full-season reliability from the split-half (odd and even
  games) correlation over the earlier complete seasons, stepped up by Spearman-Brown. On 2021-26
  that is 7 games for 5v5, 69 for the power play, 97 for the penalty kill and 31 for discipline.
- Scores are 100 x Phi(z) against the team-seasons of every complete season before the one
  ranked, at the end of each regular season: 50 is average, 99 among the best since 2021-22
  (the data goes no further back, so "of all time" means of these seasons). Early in a season
  the model's ratings still lean on last season, so scores sit nearer 50. A rating with no
  spread in the reference (a league without goalie data, say) gets no score. Trend: the overall
  score's change over `power_rankings.trend_days` (14).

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

**Terminal output (2026-10-01)**
- What every command prints is laid out in `pipelines/display.py`: views that take a command's
  result and return rich tables and panels. The markdown reports and CSVs are unchanged.
- On a terminal: colour, with PASS green, FAIL red (a failed acceptance check), WARN yellow (a
  failed data-quality check); the away team orange and the home team blue (the daily win-%
  bar); gains green, losses red. `standings` puts the conferences side by side when the window
  is wide enough (about 180 columns), else one under the other, with a dashed line under each
  division's top three and the second wild card.
- Piped or redirected: no colour, 160 columns unless `COLUMNS` says otherwise, and plain text
  (no bars). On a stream that is not UTF-8 (a Windows pipe is cp1252) the table rules are ASCII,
  and a character the code page lacks prints as "?" instead of stopping the command.
- Progress lines (`ingest`, `daily`) go to stderr through rich's log handler; errors print red
  on stderr. `model-version` stays bare text for scripts.

**Tooling**
- `pyyaml` was added (the spec requires a YAML config) and `hatchling` is the build backend.
  `rich` is listed too: typer installs it anyway, and `pipelines/display.py` imports it.
  No plotting library: charts are hand-written SVG in `core/eval/plots.py`.
- Beyond the spec's layout: `core/config.py`, `core/data/http.py`, `core/data/store.py`,
  `core/eval/plots.py`, `core/eval/report.py`, `core/game_model/adjustments.py`, `core/data/fit_cache.py`,
  `pipelines/cli.py`, `pipelines/display.py`, `pipelines/power_run.py`, `pipelines/backtest_report.py`, and `shots.py`, `xg.py`, `game_model.py`,
  `goalies.py`, `verify.py`, `tiebreakers.py`, `standings_check.py`, `starters.py` in
  `sports/nhl/`. Tables beyond the spec: `shots` and `xg_models` (migration 0002),
  `game_venues` (0003) and `goalie_rosters` (0005). Migration 0004 adds an index on goal rows.

## Open items

**Left open by Phase 5**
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
- No market lines exist for past games, so neither CLV nor ROI has been measured: see "Next:
  backtest the betting on past seasons" below.
- Totals ran 0.044 goals low; fixed on 2026-10-01 to 0.010 (see the empty-net decision under
  Ratings and game model, and Results). What is left swings by season with the empty-net rates
  (+0.10 in 2023-24, -0.10 in 2025-26 with the fix), which rose in 2024-25.
- The puck line is priced high: home -1.5 at 34.2% against 32.5% observed, away -1.5 at 28.2%
  against 27.3% (ECE 1.75% and 1.45%, noise floor about 1.6%). Empty-net goals are not the cause
  (they move a 1-goal lead to 2 exactly as often as games show). The regulation score
  distribution likely has too few one-goal margins; a one-goal inflation like the tie inflation
  is the obvious candidate. It matters before betting puck lines.

**Left open by Phase 7**
- A past season's schedule is its final one: games postponed during it (many in 2021-22) sit at
  their new dates, so a simulation from a date inside a past season knows about moves made after
  it. The current season's schedule is as ingested.
- `nhl simulate` refit the scale on every run; it is now kept between runs (see Speed).

**Left open by Phase 8**
- No historical odds, so CLV and ROI are still unmeasured. Live odds need no key since
  2026-10-08 (ESPN), but only one book's: there is no line shopping across books.
- A fresh process replayed every earlier season to fit the adjustment coefficients, game
  parameters and calibration; they are now kept between runs (see Speed).
- Goalie names come from NHL.com, so an `--offline` report shows goalie ids.
- The season simulation still weighs unknown starters by the team's recent mix, which after an
  offseason is last season's goalies; the goalie lists fix this only for the day's games.
- `nhl daily` writes no `ratings_history`; the backtest does.

**Speed (2026-10-02)**
- Every command used to load pandas, scipy, statsmodels and scikit-learn before starting:
  about 2.8 s, `--help` included. The CLI now imports each command's modules when it runs, and
  statsmodels and scikit-learn load inside the two fits that use them: `--help` and
  `model-version` 0.5 s, `standings` 1.7 s (from 2.9).
- Season-level fits (situational and goalie coefficients, score-model parameters, calibration,
  the season simulation's spread) come from earlier seasons only, and fitting them replays every
  earlier game day. `core/data/fit_cache.py` keeps each in a JSON file in `data/fits/` (beside
  the database; git-ignored) under a digest of the code they run (`core/`, `sports/`,
  `pipelines/season_run.py`), the library versions, the settings (the config less `paths`,
  `ingest`, `odds_api`, `betting`, `daily`, `power_rankings`) and a checksum of the earlier
  seasons' data. Any change to those refits; new games of the current season do not. A kept fit
  is the fitted value itself, so predictions do not change (by test). Deleting `data/fits/`
  forces a refit. Measured on the first PC: `daily --offline` 214 s cold, 21 s kept; `power`
  134 s and 5 s; `simulate` 97 s and 23 s (the 10,000 seasons themselves).
- numpy runs single-threaded under the CLI (set in `pipelines/cli.py`, before numpy loads;
  the usual environment variables override it): its matrices are small and thread start-up
  cost more than it gave, more so with other programs busy. A cold replay: 217 s with numpy's
  12 threads, 133 s with one; the xG fit 176 s and 162 s.
- Run times swung between about 1 and 4 minutes for the same cold work on the first PC, with
  other programs running. A cold replay is about 45,000 small SQL reads and per-day pandas
  frames; batching the per-game reads (starters, venues) per season is the next lever, if the
  first run after a change ever matters.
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
