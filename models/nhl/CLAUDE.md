# NHL Projection Model — Build Spec

You are building an NHL game and season projection model from an empty directory. Follow this spec exactly. Work phase by phase; stop at the end of each phase, run its acceptance checks, and report results before continuing.

## Goal

For every NHL game, produce a calibrated **score distribution** for each team. From it, derive win probability, puck line, and totals probabilities. Aggregate games into season and playoff odds. Compare everything against the betting market and track closing line value (CLV).

Priorities, in order:
1. No data leakage.
2. Calibration.
3. Accuracy.
4. Speed.

## Architecture

The core is sport-agnostic. NHL is the first adapter. Nothing in `core/` may import from `sports/`.

```mermaid
flowchart LR
  subgraph A[Sport adapters]
    NHL[NHL adapter<br/>goalies, xG, Poisson goals]
  end
  subgraph C[Shared core]
    D[Data store<br/>point-in-time snapshots] --> R[Ratings engine<br/>priors, decay, home ice]
    R --> G[Game model<br/>score distributions]
    G --> S[Season sim<br/>Monte Carlo]
    G --> B[Betting<br/>no-vig edge, Kelly]
    S --> E[Evaluation<br/>backtest, CLV, calibration]
    B --> E
  end
  NHL --> D
  NHL --> G
```

## Stack

- Python 3.11+ with `uv`
- `pandas`, `numpy`, `scipy`, `statsmodels`, `scikit-learn` (calibration only)
- SQLite via `sqlite3`, with SQL migrations in `db/migrations/`
- `httpx` with retry and backoff, plus an on-disk raw JSON cache
- `pytest`
- `typer` for the CLI

Do not add other dependencies without stating why.

## Directory layout

```
nhl-projections/
├── CLAUDE.md
├── pyproject.toml
├── config/nhl.yaml            # all tunable params live here, never hardcoded
├── core/
│   ├── data/                  # db.py, snapshots.py (as_of queries)
│   ├── ratings/               # poisson_ratings.py, priors.py
│   ├── game_model/            # score_dist.py, derived.py (ML, puck line, totals)
│   ├── season/                # simulate.py, standings.py
│   ├── betting/               # odds.py (vig removal), edge.py, kelly.py
│   └── eval/                  # backtest.py, metrics.py, calibration.py, clv.py
├── sports/
│   ├── base.py                # SportAdapter ABC
│   └── nhl/                   # adapter.py, ingest.py, features.py, tiebreakers.py
├── pipelines/                 # daily_run.py, backtest_run.py
├── db/migrations/
├── data/raw/                  # cached API JSON (gitignored)
├── outputs/                   # predictions, sims, reports
└── tests/
```

## Adapter contract (`sports/base.py`)

```python
class SportAdapter(ABC):
    def load_games(self, season: int) -> pd.DataFrame: ...
    def build_features(self, game_id: int, as_of: datetime) -> dict: ...
    def team_ratings(self, as_of: datetime) -> pd.DataFrame: ...
    def score_distribution(self, game_id: int, as_of: datetime) -> ScoreDist: ...
    def standings_rules(self) -> StandingsRules: ...
    def playoff_format(self) -> PlayoffSpec: ...
```

`ScoreDist` holds a joint probability matrix `P[home_goals, away_goals]` for regulation (0–10 goals each), plus `p_home_ot_win`. All market probabilities are computed from `ScoreDist` in `core/game_model/derived.py`, and nowhere else.

## Database schema

Every table that can change over time carries `snapshot_ts`. `predictions` is append-only.

| Table | Columns |
|---|---|
| `teams` | team_id, abbrev, name, division, conference |
| `games` | game_id, season, game_type, date, start_ts, home_id, away_id, home_score, away_score, end_type (REG/OT/SO), home_rest_days, away_rest_days |
| `team_game_stats` | game_id, team_id, goals, shots, xg, xg_5v5, xga_5v5, pp_opps, pp_goals, pk_opps, pk_ga |
| `goalie_games` | game_id, team_id, goalie_id, started, toi, shots_against, goals_against, xg_against |
| `goalie_starts` | game_id, team_id, goalie_id, status (projected/confirmed/actual), snapshot_ts |
| `ratings_history` | team_id, as_of, off, def, home_adv, model_version |
| `market_lines` | game_id, book, market (ml/puckline/total), side, line, price_american, snapshot_ts, is_closing |
| `predictions` | pred_id, game_id, model_version, created_ts, as_of, home_xg, away_xg, p_home_win, p_home_pl, p_over, total_line, dist_blob |
| `bets` | bet_id, pred_id, market, side, line, price, stake, closing_price, result, clv |

## Data sources

- **Schedule, results, boxscores, play-by-play:** `https://api-web.nhle.com/v1/`. Relevant endpoints: `schedule/{date}`, `gamecenter/{id}/boxscore`, `gamecenter/{id}/play-by-play`, `standings/{date}`. For team stats, use `https://api.nhle.com/stats/rest`. Confirm the endpoints respond before writing ingest code. Cache all raw JSON.
- **xG:** compute your own from play-by-play shot events. Fit a logistic model on shot distance, angle, shot type, rebound flag (a shot within 3 seconds of the previous shot), rush flag, and strength state. Train only on seasons before the season being predicted.
- **Odds:** implement a CSV importer in the `market_lines` format first. Add a live odds API client (for example The Odds API, with the key read from the `ODDS_API_KEY` environment variable) as an optional module.
- **Backfill:** seasons 2021-22 through the current season. Regular season and playoffs only (`game_type` 2 and 3).

## NHL model specifics

**Ratings.** Fit a Poisson regression on goals, with team offense and defense parameters and a home-ice term. Weight past games exponentially with a half-life of about 30 games (a config value). Ratings are refit as-of each game date using only games that finished before that date.

- **Blend:** the rating input combines actual goals with 5v5 xG, using a weight set in config. The starting weight for xG is 0.6.
- **Preseason prior:** start each team at its previous season's rating regressed 50% toward league average (a config value). Let the prior's weight fade as the season's games accumulate.

**Goalie adjustment.** This is the single biggest game-level input. Compute each goalie's goals saved above expected (GSAx) per shot, shrunk heavily toward zero; use shrinkage equivalent to about 1,500 shots of league-average play. Adjust the opponent's expected goals by the starting goalie's GSAx relative to the team's average goalie.

- **Live:** use the confirmed starter if there is one, otherwise the projected starter.
- **Backtest:** use the actual starter, and flag this in reports as mild leakage. A later phase adds a starter-uncertainty mode that mixes the two most likely starters.

**Situational adjustments.** All coefficients are fit, not hand-set:
- back-to-back games, separately for the skaters and for the starting goalie,
- rest days,
- travel across time zones.

**Score distribution.** Model regulation goals for each team as Poisson with means `λ_home` and `λ_away`. Add a small positive correlation using a bivariate Poisson or a Dixon-Coles-style adjustment; the correlation parameter is fit.

- **Empty-net goals:** these inflate the chance of a 2+ goal margin. Model them as a post-adjustment that shifts probability from 1-goal regulation outcomes to 2-goal outcomes. Fit the adjustment from historical data.
- **Overtime and shootout:** games tied after regulation go to OT. Home OT win probability is a logistic function of the λ difference, fit on past OT games. Model shootouts as nearly 50/50.

**Derived markets.**
- **Moneyline:** includes OT and shootout.
- **Puck line ±1.5:** uses final margin, where an OT or shootout win always has a margin of 1.
- **Totals:** OT counts as +1 goal for the winner, and a shootout win counts as +1 goal. Handle whole-number lines, which can push.

**Season simulation.** Simulate at least 10,000 seasons. Take the number of games from the schedule; do not hardcode it.

- **Points:** 2 for a win, 1 for an OT or shootout loss.
- **Tiebreakers and playoff format:** implement the current NHL tiebreaker order (points %, then regulation wins, then regulation + OT wins, then total wins, and so on) and the current format (top 3 in each division plus 2 wild cards per conference). Verify both against NHL.com and cite the source in `tiebreakers.py`.
- **Uncertainty:** perturb each team's rating once per simulated season with its posterior uncertainty.

**Calibration.** Apply Platt scaling to the win probability. Fit it on a held-out prior season only.

**Betting.**
- **Vig removal:** use the multiplicative method.
- **Edge:** model probability minus no-vig market probability.
- **Stake sizing:** quarter-Kelly, capped at 2% of bankroll per bet.
- **Threshold:** only flag bets with edge ≥ 2.5%. Every threshold is a config value.
- **Logging:** record CLV for every flagged bet.

## Rules

1. Every query that feeds a prediction goes through `core/data/snapshots.py` with an `as_of` timestamp. There must be a test that fails if a prediction uses any row with a timestamp at or after the game's start.
2. Walk-forward only. Never fit on data from the same day as, or after, the game being predicted.
3. Every prediction row records `model_version` (a git short hash plus a hash of the config).
4. All magic numbers live in `config/nhl.yaml`.
5. Keep functions small and typed. Test the math in `derived.py` against hand-computed cases.

## Phases and acceptance criteria

| # | Phase | Done when |
|---|---|---|
| 0 | Scaffold: layout, `pyproject.toml`, migrations, CLI skeleton, `pytest` passing | `uv run nhl --help` works and the tests are green |
| 1 | Ingest: schedule, boxscores, play-by-play, and goalies for 2021-22 onward | Game counts match the official schedule and scores match the boxscores (100%) |
| 2 | xG model | Held-out season log loss is better than a distance-only baseline; a calibration plot is saved |
| 3 | Ratings plus the Poisson game model (no goalie adjustment yet) | Walk-forward backtest runs end to end |
| 4 | Backtest and metrics: log loss, Brier score, win accuracy, ECE, and MAE of totals | Report compares against two baselines: always pick home, and ratings from goals only |
| 5 | Goalie and situational adjustments, plus Platt calibration | Log loss improves on phase 3; ECE < 0.03 on a held-out season |
| 6 | Derived markets and betting layer | Puck line and totals probabilities sum correctly; the edge/Kelly tests pass |
| 7 | Season simulation | Simulated standings total the right points and tiebreakers are unit-tested; the sim reproduces a finished season's standings when fed its actual results |
| 8 | Daily pipeline: `uv run nhl daily --date YYYY-MM-DD` | Pulls games, starters, and lines, then writes predictions, flagged bets, and a markdown report to `outputs/` |

**Performance targets on held-out seasons.** Hockey is close to a coin flip, so these are realistic:
- win log loss ≤ 0.680,
- win accuracy about 58–60%,
- ECE < 0.03,
- positive average CLV on flagged bets.

If a result is much better than these, check for leakage before reporting it as a success.

## Report format (end of each phase)

Report four things:
1. What was built.
2. Test results.
3. Metrics compared with the previous phase.
4. Any leakage risks or assumptions made.

Keep each report under 20 lines.
