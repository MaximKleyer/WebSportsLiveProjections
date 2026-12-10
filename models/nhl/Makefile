# The model's pipeline, one step per target. Each is a thin wrapper over the `nhl` command
# (pipelines/cli.py), so CI, Docker and a laptop all run the same thing. On Windows without
# make, run the command on the right directly.
.PHONY: setup test ingest features train evaluate predict simulate

setup:      ## install the pinned environment
	uv sync

test:       ## the test suite (no network, no data needed)
	uv run pytest

ingest:     ## schedule, results, box scores, play-by-play and shots from the NHL's API
	uv run nhl ingest

features:   ## fit the expected-goals models and score every shot
	uv run nhl xg

train:      ## walk-forward fit of ratings, adjustments and calibration, with predictions stored
	uv run nhl backtest

evaluate:   ## score the model against its baselines: log loss, Brier, accuracy, calibration
	uv run nhl report

predict:    ## predict the next game day and flag bets
	uv run nhl daily

simulate:   ## season and playoff odds
	uv run nhl simulate
