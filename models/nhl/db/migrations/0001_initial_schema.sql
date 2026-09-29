-- The CLAUDE.md "Database schema", column for column, plus integrity guards.
--
-- Conventions
--   * Timestamps (*_ts, as_of) are UTC text 'YYYY-MM-DDTHH:MM:SSZ' and dates are 'YYYY-MM-DD'.
--     CHECKs reject every other spelling, so string comparison is chronological and as_of
--     filters are exact. They use IS, not =, so unparseable text fails instead of passing as NULL.
--   * snapshot_ts is when a fact became known (a line was quoted, a starter was announced),
--     not when it was ingested.
--   * Tables are STRICT, so SQLite enforces the declared column types.
--   * Migration files must not contain BEGIN/COMMIT: the runner wraps each file in one transaction.

CREATE TABLE teams (
    team_id     INTEGER PRIMARY KEY,
    abbrev      TEXT NOT NULL,
    name        TEXT NOT NULL,
    division    TEXT,
    conference  TEXT
) STRICT;

CREATE TABLE games (
    game_id         INTEGER PRIMARY KEY,
    season          INTEGER NOT NULL,                                -- NHL season id, e.g. 20242025
    game_type       INTEGER NOT NULL CHECK (game_type IN (2, 3)),   -- 2 regular season, 3 playoffs
    date            TEXT NOT NULL CHECK (date IS strftime('%Y-%m-%d', date)),
    start_ts        TEXT NOT NULL CHECK (start_ts IS strftime('%Y-%m-%dT%H:%M:%SZ', start_ts)),
    home_id         INTEGER NOT NULL REFERENCES teams (team_id),
    away_id         INTEGER NOT NULL REFERENCES teams (team_id),
    home_score      INTEGER CHECK (home_score >= 0),
    away_score      INTEGER CHECK (away_score >= 0),
    end_type        TEXT CHECK (end_type IN ('REG', 'OT', 'SO')),
    home_rest_days  INTEGER CHECK (home_rest_days >= 0),
    away_rest_days  INTEGER CHECK (away_rest_days >= 0),
    CHECK (home_id <> away_id),
    -- Unplayed games have no result. Final games have both scores and end_type, cannot be
    -- tied, and OT/SO games are decided by exactly one goal (the shootout winner gets +1).
    CHECK ((home_score IS NULL) = (away_score IS NULL)
           AND (home_score IS NULL) = (end_type IS NULL)),
    CHECK (home_score IS NULL OR home_score <> away_score),
    CHECK (end_type IS NULL OR end_type = 'REG' OR abs(home_score - away_score) = 1)
) STRICT;

CREATE INDEX games_date ON games (date);
CREATE INDEX games_start_ts ON games (start_ts);
CREATE INDEX games_season ON games (season, game_type);
CREATE INDEX games_home ON games (home_id, start_ts);
CREATE INDEX games_away ON games (away_id, start_ts);

CREATE TABLE team_game_stats (
    game_id   INTEGER NOT NULL REFERENCES games (game_id),
    team_id   INTEGER NOT NULL REFERENCES teams (team_id),
    goals     INTEGER CHECK (goals >= 0),
    shots     INTEGER CHECK (shots >= 0),
    xg        REAL CHECK (xg >= 0),
    xg_5v5    REAL CHECK (xg_5v5 >= 0),
    xga_5v5   REAL CHECK (xga_5v5 >= 0),
    pp_opps   INTEGER CHECK (pp_opps >= 0),
    pp_goals  INTEGER CHECK (pp_goals >= 0),
    pk_opps   INTEGER CHECK (pk_opps >= 0),
    pk_ga     INTEGER CHECK (pk_ga >= 0),
    PRIMARY KEY (game_id, team_id)
) STRICT;

CREATE INDEX team_game_stats_team ON team_game_stats (team_id);

CREATE TABLE goalie_games (
    game_id        INTEGER NOT NULL REFERENCES games (game_id),
    team_id        INTEGER NOT NULL REFERENCES teams (team_id),
    goalie_id      INTEGER NOT NULL,
    started        INTEGER NOT NULL CHECK (started IN (0, 1)),
    toi            INTEGER CHECK (toi >= 0),                        -- seconds
    shots_against  INTEGER CHECK (shots_against >= 0),
    goals_against  INTEGER CHECK (goals_against >= 0),
    xg_against     REAL CHECK (xg_against >= 0),
    PRIMARY KEY (game_id, goalie_id)
) STRICT;

CREATE UNIQUE INDEX goalie_games_one_starter ON goalie_games (game_id, team_id) WHERE started = 1;
CREATE INDEX goalie_games_goalie ON goalie_games (goalie_id);

CREATE TABLE goalie_starts (
    game_id      INTEGER NOT NULL REFERENCES games (game_id),
    team_id      INTEGER NOT NULL REFERENCES teams (team_id),
    goalie_id    INTEGER NOT NULL,
    status       TEXT NOT NULL CHECK (status IN ('projected', 'confirmed', 'actual')),
    snapshot_ts  TEXT NOT NULL CHECK (snapshot_ts IS strftime('%Y-%m-%dT%H:%M:%SZ', snapshot_ts)),
    PRIMARY KEY (game_id, team_id, status, snapshot_ts)
) STRICT;

CREATE TABLE ratings_history (
    team_id        INTEGER NOT NULL REFERENCES teams (team_id),
    as_of          TEXT NOT NULL CHECK (as_of IS strftime('%Y-%m-%dT%H:%M:%SZ', as_of)),
    off            REAL NOT NULL,
    def            REAL NOT NULL,
    home_adv       REAL NOT NULL,
    model_version  TEXT NOT NULL,
    PRIMARY KEY (team_id, as_of, model_version)
) STRICT;

CREATE INDEX ratings_history_version ON ratings_history (model_version, as_of);

CREATE TABLE market_lines (
    game_id         INTEGER NOT NULL REFERENCES games (game_id),
    book            TEXT NOT NULL,
    market          TEXT NOT NULL CHECK (market IN ('ml', 'puckline', 'total')),
    side            TEXT NOT NULL,
    line            REAL,                                           -- NULL for ml
    price_american  INTEGER NOT NULL CHECK (price_american <= -100 OR price_american >= 100),
    snapshot_ts     TEXT NOT NULL CHECK (snapshot_ts IS strftime('%Y-%m-%dT%H:%M:%SZ', snapshot_ts)),
    is_closing      INTEGER NOT NULL DEFAULT 0 CHECK (is_closing IN (0, 1)),
    CHECK (CASE market WHEN 'total' THEN side IN ('over', 'under') ELSE side IN ('home', 'away') END),
    CHECK ((market = 'ml') = (line IS NULL))
) STRICT;

CREATE UNIQUE INDEX market_lines_quote
    ON market_lines (game_id, book, market, side, ifnull(line, 0), snapshot_ts);
-- One closing quote per book, market and side, so CLV is unambiguous.
CREATE UNIQUE INDEX market_lines_closing
    ON market_lines (game_id, book, market, side) WHERE is_closing = 1;

CREATE TABLE predictions (
    pred_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    game_id        INTEGER NOT NULL REFERENCES games (game_id),
    model_version  TEXT NOT NULL,
    created_ts     TEXT NOT NULL CHECK (created_ts IS strftime('%Y-%m-%dT%H:%M:%SZ', created_ts)),
    as_of          TEXT NOT NULL CHECK (as_of IS strftime('%Y-%m-%dT%H:%M:%SZ', as_of)),
    home_xg        REAL CHECK (home_xg >= 0),
    away_xg        REAL CHECK (away_xg >= 0),
    p_home_win     REAL NOT NULL CHECK (p_home_win BETWEEN 0 AND 1),  -- including OT and SO
    p_home_pl      REAL CHECK (p_home_pl BETWEEN 0 AND 1),            -- home -1.5
    p_over         REAL CHECK (p_over BETWEEN 0 AND 1),
    total_line     REAL,
    dist_blob      BLOB,
    CHECK (as_of <= created_ts),
    CHECK ((p_over IS NULL) = (total_line IS NULL))
) STRICT;

CREATE INDEX predictions_game ON predictions (game_id, model_version);

-- Rule 1 backstop: a prediction's information cutoff must be before puck drop.
CREATE TRIGGER predictions_as_of_before_start
BEFORE INSERT ON predictions
WHEN NEW.as_of >= (SELECT start_ts FROM games WHERE game_id = NEW.game_id)
BEGIN
    SELECT RAISE(ABORT, 'leakage: predictions.as_of must be before the game start_ts');
END;

CREATE TRIGGER predictions_no_update
BEFORE UPDATE ON predictions
BEGIN
    SELECT RAISE(ABORT, 'predictions is append-only');
END;

CREATE TRIGGER predictions_no_delete
BEFORE DELETE ON predictions
BEGIN
    SELECT RAISE(ABORT, 'predictions is append-only');
END;

CREATE TABLE bets (
    bet_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    pred_id        INTEGER NOT NULL REFERENCES predictions (pred_id),
    market         TEXT NOT NULL CHECK (market IN ('ml', 'puckline', 'total')),
    side           TEXT NOT NULL,
    line           REAL,
    price          INTEGER NOT NULL CHECK (price <= -100 OR price >= 100),        -- American odds
    stake          REAL NOT NULL CHECK (stake > 0),
    closing_price  INTEGER CHECK (closing_price <= -100 OR closing_price >= 100),
    result         TEXT CHECK (result IN ('win', 'loss', 'push', 'void')),
    clv            REAL,
    CHECK (CASE market WHEN 'total' THEN side IN ('over', 'under') ELSE side IN ('home', 'away') END),
    CHECK ((market = 'ml') = (line IS NULL))
) STRICT;

CREATE INDEX bets_pred ON bets (pred_id);

-- A bet's terms are fixed when it is flagged; only the settlement fields are filled in later.
CREATE TRIGGER bets_terms_immutable
BEFORE UPDATE ON bets
WHEN NEW.bet_id IS NOT OLD.bet_id OR NEW.pred_id IS NOT OLD.pred_id
  OR NEW.market IS NOT OLD.market OR NEW.side IS NOT OLD.side OR NEW.line IS NOT OLD.line
  OR NEW.price IS NOT OLD.price OR NEW.stake IS NOT OLD.stake
BEGIN
    SELECT RAISE(ABORT, 'bets: only closing_price, result and clv can change after a bet is logged');
END;
