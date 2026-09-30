-- Goals by game, for the ratings' point-in-time queries.
--
-- Every ratings fit counts each team's regulation, non-empty-net goals in the season's games so
-- far. Without this index that reads all of a game's attempts (about 90) to find its goals
-- (about 6), more than a thousand times per backtest. The index holds only the goal rows and
-- every column those queries read, so they never touch the table.

CREATE INDEX shots_goals ON shots (game_id, team_id, period, empty_net) WHERE event_type = 'goal';
