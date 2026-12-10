-- Each team's goalies, as the NHL's game centre listed them when the daily run looked.
--
-- A table beyond the CLAUDE.md schema, like game_venues. The NHL names no starter before puck
-- drop, but the page of a game not yet played lists each side's goalies, which is how the model
-- learns of an offseason signing or a trade before the goalie has played for his new team. With
-- no starter on record, the likely starters come from the team's latest list known before a
-- prediction. snapshot_ts is when the list was fetched.

CREATE TABLE goalie_rosters (
    team_id      INTEGER NOT NULL REFERENCES teams (team_id),
    goalie_id    INTEGER NOT NULL,
    snapshot_ts  TEXT NOT NULL CHECK (snapshot_ts IS strftime('%Y-%m-%dT%H:%M:%SZ', snapshot_ts)),
    PRIMARY KEY (team_id, snapshot_ts, goalie_id)
) STRICT;
