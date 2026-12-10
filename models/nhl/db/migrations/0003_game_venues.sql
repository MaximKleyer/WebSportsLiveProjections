-- Where each game is played, from the schedule: the venue's clock and whether the site is neutral.
--
-- A table beyond the CLAUDE.md schema, like shots and xg_models: `games` stays column for column.
-- Both offsets are minutes east of UTC at puck drop (Eastern is -240 or -300). The model measures
-- travel as the change in (utc_offset_min - eastern_utc_offset_min) between a team's consecutive
-- games: a venue's distance from Eastern time, which a daylight-saving switch does not move.
-- These are schedule facts, known well before the game, so the table carries no snapshot_ts.

CREATE TABLE game_venues (
    game_id                 INTEGER PRIMARY KEY REFERENCES games (game_id) ON DELETE CASCADE,
    utc_offset_min          INTEGER CHECK (utc_offset_min BETWEEN -720 AND 840),
    eastern_utc_offset_min  INTEGER CHECK (eastern_utc_offset_min IN (-300, -240)),
    neutral_site            INTEGER CHECK (neutral_site IN (0, 1))
) STRICT;
