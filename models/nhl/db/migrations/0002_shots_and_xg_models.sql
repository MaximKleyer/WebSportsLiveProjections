-- Shot attempts from play-by-play, and the walk-forward xG models that score them.
--
-- shots: every unblocked attempt (goal, shot on goal, missed shot) outside the shootout.
--   Coordinates are in feet, normalized so the shooting team attacks the net at +x.
--   The prev_* columns are raw ingredients; the xG model derives its rebound and rush flags
--   from them with windows set in config. xg comes from the model for the game's season,
--   which is trained only on earlier seasons. It stays NULL where no such model exists
--   (the first season) or the attempt is outside the model (empty net, penalty shot).
-- xg_models: one row per season scored, recording exactly which seasons trained it.

CREATE TABLE shots (
    game_id           INTEGER NOT NULL REFERENCES games (game_id),
    event_id          INTEGER NOT NULL,
    team_id           INTEGER NOT NULL REFERENCES teams (team_id),  -- shooting team
    shooter_id        INTEGER,
    goalie_id         INTEGER,                                      -- defending goalie in net
    period            INTEGER NOT NULL CHECK (period >= 1),
    period_time_s     INTEGER NOT NULL CHECK (period_time_s >= 0),  -- elapsed in the period
    event_type        TEXT NOT NULL CHECK (event_type IN ('goal', 'shot-on-goal', 'missed-shot')),
    x                 REAL,
    y                 REAL,
    shot_type         TEXT,
    shooter_skaters   INTEGER CHECK (shooter_skaters BETWEEN 0 AND 6),
    defender_skaters  INTEGER CHECK (defender_skaters BETWEEN 0 AND 6),
    empty_net         INTEGER NOT NULL CHECK (empty_net IN (0, 1)),
    prev_shot_gap_s   INTEGER CHECK (prev_shot_gap_s >= 0),   -- since the team's previous attempt, same period
    prev_event_gap_s  INTEGER CHECK (prev_event_gap_s >= 0),  -- since the previous located event, same period
    prev_event_x      REAL,                                    -- that event's x, normalized like x
    prev_event_type   TEXT,                                    -- that event's typeDescKey (e.g. faceoff)
    xg                REAL CHECK (xg BETWEEN 0 AND 1),
    PRIMARY KEY (game_id, event_id)
) STRICT;

CREATE INDEX shots_team ON shots (team_id);
CREATE INDEX shots_goalie ON shots (goalie_id);

CREATE TABLE xg_models (
    season         INTEGER PRIMARY KEY,   -- the season whose shots this model scores
    train_seasons  TEXT NOT NULL,         -- JSON list; every season is before `season`
    spec           TEXT NOT NULL,         -- JSON feature spec the coefficients apply to
    coefficients   TEXT NOT NULL,         -- JSON {feature: coefficient}
    n_train        INTEGER NOT NULL CHECK (n_train > 0),
    model_version  TEXT NOT NULL,
    created_ts     TEXT NOT NULL CHECK (created_ts IS strftime('%Y-%m-%dT%H:%M:%SZ', created_ts))
) STRICT;
