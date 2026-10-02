"""What the `nhl` commands print: tables and panels on a terminal, plain text when piped.

Each view takes what a command computed and returns something for a rich Console to print.
Nothing here computes a result or writes a file; the markdown reports and CSVs are written by
the pipelines as before. rich drops colour when the output is not a terminal, and draws its
boxes in ASCII when the output's encoding is not UTF-8 (a Windows pipe is cp1252), so the text
here is ASCII too. The few other glyphs (the win-probability bars, the dot between facts, the
dashed playoff lines) are picked as a view is drawn, from the console it is drawn on.
"""

import math
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from pathlib import Path

import pandas as pd
from rich import box
from rich.columns import Columns
from rich.console import Console, ConsoleOptions, Group, RenderableType, RenderResult
from rich.measure import Measurement
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from core.betting import markets, odds_api
from core.betting.lines import MarketLine
from core.config import pins_code
from pipelines import backtest_report, backtest_run, bets_run, daily_run, power_run, season_run
from sports.nhl import xg as nhl_xg
from sports.nhl.ingest import SeasonResult
from sports.nhl.tiebreakers import DIVISION_TITLE
from sports.nhl.verify import Check
from sports.nhl.xg import season_label

AWAY, HOME = "#eb6834", "#2a78d6"  # orange and blue, wherever the away and home teams are told apart
GOOD, BAD, WARN, DIM = "green", "red", "yellow", "dim"
PIPED_WIDTH = 160  # columns when the output is not a terminal: rich's default of 80 would wrap tables
BAR_WIDTH, MIN_BAR = 20, 6  # the win-probability bar's longest, and the shortest worth drawing


def console(*, stderr: bool = False) -> Console:
    """A console for a command's output, or (`stderr`) for its errors and progress.

    On a stream whose encoding is not UTF-8, a character it lacks (a goalie's "ě" in cp1252)
    prints as "?" rather than stopping the command.
    """
    stream = sys.stderr if stderr else sys.stdout
    if not (getattr(stream, "encoding", None) or "utf-8").lower().startswith("utf") and hasattr(stream, "reconfigure"):
        stream.reconfigure(errors="replace")
    out = Console(stderr=stderr, highlight=False, markup=False, emoji=False)
    if not out.is_terminal and "COLUMNS" not in os.environ:
        out.width = PIPED_WIDTH
    return out


# --- Glyphs that depend on the console ------------------------------------------------------------


class _Rules(box.Box):
    """A rule under a table's header, and a dashed one after a row that ends a section (a playoff
    line, a season's last check); in ASCII where box characters may not print."""

    def __init__(self) -> None:
        super().__init__("    \n    \n ── \n    \n ╌╌ \n    \n    \n    \n")
        self.plain = box.Box("    \n    \n -- \n    \n .. \n    \n    \n    \n", ascii=True)

    def substitute(self, options: ConsoleOptions, safe: bool = True) -> box.Box:
        return self.plain if options.ascii_only or (safe and options.legacy_windows) else self


RULES = _Rules()


class Facts:
    """Facts on one line with a middle dot between them, or a bar where only ASCII prints."""

    def __init__(self, *facts: str | Text) -> None:
        self.facts = [Text(fact) if isinstance(fact, str) else fact for fact in facts if fact]

    def _line(self, options: ConsoleOptions) -> Text:
        return Text(" | " if options.ascii_only else " · ", style=DIM).join(self.facts)

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        yield self._line(options)

    def __rich_measure__(self, console: Console, options: ConsoleOptions) -> Measurement:
        return Measurement.get(console, options, self._line(options))


class WinBar:
    """The away and home teams' chances of winning. On a colour terminal that takes UTF-8, a bar
    in the teams' colours runs between them, as long as its column allows."""

    def __init__(self, p_away: float) -> None:
        self.p_away = p_away

    def _ends(self) -> tuple[Text, Text]:
        away, home = self.p_away, 1 - self.p_away
        return (Text(f"{away:>5.1%}", style="bold" if away > home else ""),
                Text(f"{home:<5.1%}", style="bold" if home > away else ""))

    @staticmethod
    def _drawn(console: Console, options: ConsoleOptions) -> bool:
        colour = console.color_system is not None and not console.no_color  # NO_COLOR would leave one grey bar
        return colour and not options.ascii_only and not options.legacy_windows

    def __rich_measure__(self, console: Console, options: ConsoleOptions) -> Measurement:
        away, home = self._ends()
        plain = away.cell_len + home.cell_len + 3  # "42.6% - 57.4%"
        return Measurement(plain, plain - 1 + BAR_WIDTH if self._drawn(console, options) else plain)

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        away, home = self._ends()
        room = min(BAR_WIDTH, options.max_width - away.cell_len - home.cell_len - 2)
        if not self._drawn(console, options) or room < MIN_BAR:
            yield Text.assemble(away, " - ", home)
            return
        filled = round(self.p_away * room)
        yield Text.assemble(away, " ", ("━" * filled, AWAY), ("━" * (room - filled), HOME), " ", home)


# --- Shared pieces ----------------------------------------------------------------------------------


def status(passed: bool, acceptance: bool = True) -> Text:
    """PASS; FAIL for an acceptance check that failed; WARN for any other check that failed."""
    if passed:
        return Text("PASS", style=f"bold {GOOD}")
    return Text("FAIL", style=f"bold {BAD}") if acceptance else Text("WARN", style=f"bold {WARN}")


def _signed(value: float, text: str) -> Text:
    return Text(text, style=GOOD if value > 0 else BAD if value < 0 else "")


def _count(n: int, noun: str) -> str:
    return f"{n:,} {noun}" + ("" if n == 1 else "s")


def _long_date(day: str) -> str:
    moment = date.fromisoformat(day)
    return f"{moment:%A, %B} {moment.day}, {moment.year}"


def _table(title: str | None = None, caption: str | None = None) -> Table:
    """A table with a rule under its header; columns two spaces apart (a pad, then the blank divider)."""
    return Table(box=RULES, show_edge=False, pad_edge=False, padding=(0, 1, 0, 0), header_style=DIM, title=title,
                 title_style="bold", title_justify="left", caption=caption, caption_style=DIM, caption_justify="left")


def _spaced(*parts: RenderableType | None) -> Group:
    """The parts, None left out, with a blank line between them."""
    kept = [part for part in parts if part is not None]
    return Group(*(item for index, part in enumerate(kept) for item in ((Text(), part) if index else (part,))))


def _written(folder: Path, *names: str) -> Text:
    return Text.assemble(("Wrote ", DIM), ", ".join(names), (" in ", DIM), str(folder))


def _team(abbrev: str, name: str) -> Text:
    return Text.assemble((abbrev, "bold"), "  ", (name, DIM))


def _span(seasons: Sequence[int]) -> str:
    first, last = season_label(min(seasons)), season_label(max(seasons))
    return first if first == last else f"{first} to {last}"


# --- Data: migrate, ingest, verify, xg ----------------------------------------------------------


def migrate_view(applied: Sequence[str], path: Path) -> Group:
    return Group(*(Text.assemble(("applied ", GOOD), name) for name in applied),
                 Text.assemble("database up to date: ", (str(path), DIM)))


def ingest_line(result: SeasonResult) -> Text:
    """One season's ingest, printed as soon as it is done."""
    failed = len(result.failed)
    return Text.assemble(
        (season_label(result.season), "bold"),
        f"  {_count(result.scheduled, 'game')}, {result.finished:,} finished loaded,"
        f" {len(result.pruned)} unscheduled removed, ",
        (f"{failed} failed", BAD if failed else GOOD),
    )


def checks_view(checks: Sequence[Check]) -> Group:
    """`nhl verify` and `nhl standings --check`: every check by season, then the acceptance count."""
    table = _table()
    table.add_column("Season", no_wrap=True)
    table.add_column("Result", no_wrap=True)
    table.add_column("Check", no_wrap=True)
    table.add_column("Detail")
    for index, check in enumerate(checks):
        first = index == 0 or checks[index - 1].season != check.season
        last = index == len(checks) - 1 or checks[index + 1].season != check.season
        table.add_row(season_label(check.season) if first else "", status(check.passed, check.acceptance),
                      check.name, check.detail, end_section=last)
    failed = sum(check.acceptance and not check.passed for check in checks)
    total = sum(check.acceptance for check in checks)
    verdict = Text(f"Acceptance: {failed} of {_count(total, 'check')} failed",
                   style=f"bold {BAD if failed or not total else GOOD}")
    return _spaced(table, verdict)


def xg_view(result: nhl_xg.XgRun, outputs: Path) -> Group:
    table = _table("Held-out seasons: the xG model against shot distance alone")
    table.add_column("Season", no_wrap=True)
    table.add_column("Trained on", no_wrap=True)
    for name in ("Shots", "Goals", "Log loss", "Distance only", "Gain", "ECE"):
        table.add_column(name, justify="right", no_wrap=True)
    for e in result.evaluations:
        gain = e.baseline_log_loss - e.log_loss
        table.add_row(season_label(e.season), _span(e.train_seasons), f"{e.shots:,}", f"{e.goals:,}",
                      f"{e.log_loss:.4f}", f"{e.baseline_log_loss:.4f}", _signed(gain, f"{gain:+.4f}"), f"{e.ece:.2%}")
    passed = nhl_xg.passed(result)
    verdict = Text.assemble(status(passed), "  every held-out season beats the distance-only baseline" if passed
                            else "  not every held-out season beats the distance-only baseline")
    return _spaced(table, verdict, _written(outputs, "xg_report.md", "xg_calibration.svg"))


# --- Backtest and report ------------------------------------------------------------------------------


def backtest_view(version: str, result: backtest_run.BacktestRun) -> Group:
    stored = (Text("predictions stored", style=GOOD) if result.stored
              else Text("nothing stored: the working tree has uncommitted changes or no git", style=WARN))
    table = _table()
    table.add_column("Season", no_wrap=True)
    for name in ("Games", "Log loss", "Accuracy", "Goals/game predicted", "Actual"):
        table.add_column(name, justify="right", no_wrap=True)
    for s in result.summaries:
        table.add_row(season_label(s.season), f"{s.games:,}", f"{s.log_loss:.4f}", f"{s.accuracy:.1%}",
                      f"{s.mean_predicted_total:.2f}", f"{s.mean_actual_total:.2f}")
    leak = None
    if result.actual_starters:
        leak = Text(f"Mild leakage: {result.actual_starters:,} games used the goalie who did start"
                    " (none was on record before).", style=WARN)
    return _spaced(Text.assemble("model_version ", (version, "bold"), "  ", stored), table, leak)


def report_view(result: backtest_report.BacktestReport, outputs: Path) -> Group:
    """`nhl report`: the forecasts compared, the verdict, and the model's other markets."""
    pooled = result.comparison.pooled
    model, ratings = pooled[backtest_report.MODEL], pooled[backtest_report.RATINGS_ONLY]
    header = Facts(Text("Walk-forward backtest", style="bold"), _span(result.comparison.seasons),
                   f"{model.games:,} games scored")
    versions = _table("Forecasts")
    versions.add_column("Forecast", no_wrap=True)
    versions.add_column("model_version", no_wrap=True)
    versions.add_column("Source", no_wrap=True)
    for name, version in result.versions.items():
        versions.add_row(name, version, "backtested now" if name in result.backtested
                         else Text("read from stored predictions", style=DIM))
    scores = _table("All scored seasons")
    scores.add_column("Forecast", no_wrap=True)
    for name in ("Games", "Log loss", "Brier", "Accuracy", "ECE", "Totals MAE"):
        scores.add_column(name, justify="right", no_wrap=True)
    for name, s in pooled.items():
        scores.add_row(name, f"{s.games:,}", f"{s.log_loss:.4f}", f"{s.brier:.4f}", f"{s.accuracy:.1%}", f"{s.ece:.2%}",
                       f"{s.totals_mae:.3f}", style="bold" if name == backtest_report.MODEL else None)
    passed = backtest_report.beats_baselines(result) and backtest_report.calibrated(result)
    verdict = Text.assemble(status(passed), f"  log loss vs ratings only {model.log_loss:.4f} vs {ratings.log_loss:.4f};"
                            f" pooled ECE {model.ece:.2%} (target {result.ece_target:.0%})")
    leak = None
    if result.actual_starter_games:
        leak = Text(f"Mild leakage: {result.actual_starter_games:,} scored games used the goalie who did start;"
                    f' "{backtest_report.NO_STARTERS}" is the model without that.', style=WARN)
    skipped = None
    if result.skipped:
        skipped = Text("Not scored: " + "; ".join(f"{season_label(season)} {reason}"
                                                  for season, reason in result.skipped.items()), style=DIM)
    return _spaced(header, versions, scores, _events(result) if result.markets else None,
                   Group(*(part for part in (verdict, leak, skipped) if part is not None)),
                   _written(outputs, "backtest_report.md", "backtest_calibration.svg"))


def _events(result: backtest_report.BacktestReport) -> Table:
    table = _table("The model's puck line, totals and overtime")
    table.add_column("Event", no_wrap=True)
    for name in ("Games", "Predicted", "Observed", "Log loss", "ECE"):
        table.add_column(name, justify="right", no_wrap=True)
    for name, e in result.markets.items():
        table.add_row(name, f"{e.games:,}", f"{e.mean_predicted:.1%}", f"{e.observed_rate:.1%}", f"{e.log_loss:.4f}",
                      f"{e.ece:.2%}")
    return table


# --- Lines, starters, bets ----------------------------------------------------------------------------


def lines_imported(quotes: int, closed: int) -> Text:
    return Text.assemble((f"{quotes:,}", "bold"), " quotes imported; ", (f"{closed:,}", "bold"), " closing quotes marked")


def lines_fetched(events: int, quotes: int, closed: int) -> Text:
    return Text.assemble((f"{events:,}", "bold"), " events: ", (f"{quotes:,}", "bold"), " quotes stored; ",
                         (f"{closed:,}", "bold"), " closing quotes marked")


def starters_imported(stored: int) -> Text:
    return Text.assemble((f"{stored:,}", "bold"), " starter announcements imported")


def odds_usage(status: odds_api.QuotaStatus) -> Facts:
    """The Odds API credits a run spent, and where the account stands in its quota month: green
    while at least one odds request a day is left, yellow below that, red when none is."""
    usage = status.usage
    day, days = (status.today - status.start).days + 1, (status.reset - status.start).days
    per_day = status.calls_left / status.days_left if status.days_left else float(status.calls_left)
    style = BAD if usage.remaining < status.call_cost else WARN if status.calls_left < status.days_left else GOOD
    return Facts(
        f"{_count(status.calls, 'call')} this run, {_count(status.credits, 'credit')}" if status.calls else "",
        f"day {day} of {days} of the quota month: {usage.used:,} of {usage.quota:,} credits used"
        + (f" ({usage.used / usage.quota:.0%})" if usage.quota else "") + f", {usage.remaining:,} left",
        Text(f"about {status.calls_left:,} more odds calls at {status.call_cost} credits, {per_day:.1f} a day until"
             f" the reset on {status.reset:%b} {status.reset.day}", style=style),
    )


def bets_view(version: str, flags: bets_run.FlagRun, games: Mapping[int, str]) -> Group:
    """`nhl bets`: the bets flagged on a date's games, and why any game had none looked for."""
    header = Text.assemble("model_version ", (version, "bold"),
                           f": {_count(len(flags.flagged), 'bet')} flagged on {_count(len(games), 'game')}")
    by_reason: dict[str, list[str]] = {}
    for game_id, reason in flags.skipped.items():
        by_reason.setdefault(reason, []).append(games.get(game_id, str(game_id)))
    skipped = [Text(f"No bets looked for on {_count(len(names), 'game')} ({', '.join(names)}): {reason}", style=DIM)
               for reason, names in by_reason.items()]
    return _spaced(header, _bets_table(flags.flagged, games, ids=True) if flags.flagged else None,
                   Group(*skipped) if skipped else None)


def _bets_table(flagged: Sequence[bets_run.Flagged], games: Mapping[int, str], *, ids: bool,
                title: str | None = None) -> Table:
    table = _table(title)
    if ids:
        table.add_column("Game ID", style=DIM, no_wrap=True)
    table.add_column("Game", no_wrap=True)
    table.add_column("Bet", no_wrap=True)
    table.add_column("Price", justify="right", no_wrap=True)
    table.add_column("Book", no_wrap=True)
    for name in ("Model", "Market", "Edge", "Stake"):
        table.add_column(name, justify="right", no_wrap=True)
    for bet in flagged:
        candidate = bet.candidate
        quote = candidate.quote
        table.add_row(*([str(bet.game_id)] if ids else []), games.get(bet.game_id, str(bet.game_id)), _bet(quote),
                      f"{quote.price_american:+d}", quote.book, f"{candidate.model_probability:.1%}",
                      f"{candidate.market_probability:.1%}", _signed(candidate.edge, f"{candidate.edge:+.1%}"),
                      f"{bet.stake:.4g}")
    return table


def _bet(quote: MarketLine) -> str:
    if quote.line is None:
        return f"{quote.market} {quote.side}"
    return f"{quote.market} {quote.side} {quote.line:+g}" if quote.market == markets.PUCK_LINE \
        else f"{quote.market} {quote.side} {quote.line:g}"


def settle_view(changed: int, ledger: bets_run.Ledger) -> Group:
    """`nhl settle`: what changed, then the record of every settled bet."""
    grid = Table.grid(padding=(0, 3))
    grid.add_column(style=DIM, no_wrap=True)
    grid.add_column()
    grid.add_row("Settled", _count(ledger.bets, "bet"))
    if ledger.bets:
        roi = ledger.profit / ledger.staked
        grid.add_row("Staked", f"{ledger.staked:.4g}")
        grid.add_row("Profit", _signed(ledger.profit, f"{ledger.profit:+.4g}"))
        grid.add_row("ROI", _signed(roi, f"{roi:+.2%}"))
        grid.add_row("Mean CLV", _clv(ledger))
    return _spaced(Text(f"{_count(changed, 'bet')} updated"), grid)


def _clv(ledger: bets_run.Ledger) -> Text:
    if ledger.mean_clv is None:
        return Text("no closing lines yet", style=DIM)
    return Text.assemble(_signed(ledger.mean_clv, f"{ledger.mean_clv:+.2%}"), f" over {_count(ledger.with_clv, 'bet')}")


def _record(ledger: bets_run.Ledger) -> Text:
    if not ledger.bets:
        return Text.assemble(("Record  ", "bold"), ("no bet settled yet", DIM))
    roi = ledger.profit / ledger.staked
    return Text.assemble(("Record  ", "bold"), f"{_count(ledger.bets, 'bet')} settled, staked {ledger.staked:.4g},"
                         " profit ", _signed(ledger.profit, f"{ledger.profit:+.4g}"), " (ROI ", _signed(roi, f"{roi:+.2%}"),
                         "); mean CLV ", _clv(ledger))


# --- Daily --------------------------------------------------------------------------------------------


def daily_view(result: daily_run.DailyRun, paths: Sequence[Path]) -> Group:
    """`nhl daily`: the run, the day's games and goalies, the bets, the record, and the files."""
    predicted = [game for game in result.games if game.prediction is not None]
    started = [f"{game.away} @ {game.home}" for game in result.games if game.prediction is None]
    report = paths[0].name + (" (with the season odds)" if result.season is not None else "")
    bets = _daily_bets(result)
    return _spaced(
        _daily_header(result, len(predicted)),
        _games(result, predicted) if predicted else Text("No game left to predict on this date.", style=WARN),
        _goalies(result, predicted) if predicted else None,
        Text("Started before the run, so not predicted: " + ", ".join(started), style=DIM) if started else None,
        *((bets, _record(result.ledger)) if result.flags.flagged else (Group(bets, _record(result.ledger)),)),
        _written(paths[0].parent, report, *(path.name for path in paths[1:])),
    )


def _daily_header(result: daily_run.DailyRun, predicted: int) -> Panel:
    pulled = result.pulled
    started = len(result.games) - predicted
    when = f"{result.now[11:16]} UTC" if result.now[:10] == result.day else f"{result.now[:10]} {result.now[11:16]} UTC"
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style=DIM, no_wrap=True)
    grid.add_column()
    grid.add_row("Games", Text.assemble((f"{predicted} of {_count(len(result.games), 'game')} predicted", "bold"),
                                        f" at {when}, each from what was known then"
                                        + (f"; {started} had started" if started else "")))
    model = Text(result.model_version)
    if not pins_code(result.model_version):
        model.append("  uncommitted changes: run from a clean commit for predictions and bets to keep", style=WARN)
    grid.add_row("Model", model)
    grid.add_row("Pulled", "offline: the database as it was" if pulled.season is None else
                 f"the {season_label(pulled.season)} schedule and results from the NHL;"
                 f" {_count(pulled.new_results, 'game')} gained a result"
                 + ("; xG brought up to date" if pulled.xg_rescored else ""))
    grid.add_row("Starters", f"{_count(pulled.starters, 'announcement')} imported"
                 + ("" if pulled.season is None else f"; goalie lists of {_count(pulled.rosters, 'team')} fetched"))
    grid.add_row("Lines", f"{_count(pulled.quotes, 'quote')} stored (live odds: {pulled.odds});"
                 f" {_count(pulled.closing_marked, 'closing quote')} marked, {_count(pulled.settled, 'bet')} settled")
    if pulled.odds_quota is not None:
        grid.add_row("Odds API", odds_usage(pulled.odds_quota))
    return Panel(grid, title=Text(f"NHL daily: {_long_date(result.day)}", style="bold"), title_align="left",
                 expand=False, border_style=DIM, padding=(0, 1))


def _games(result: daily_run.DailyRun, predicted: Sequence[daily_run.DailyGame]) -> Table:
    with_market = any(game.market_home is not None or game.total_line is not None for game in predicted)
    table = _table(caption="Score is the expected final score, an overtime or shootout winner counting one more goal."
                           " Fair odds have no margin. O is the chance the total goes over the line.")
    table.add_column("Time (ET)", style=DIM, no_wrap=True)
    table.add_column("Game", no_wrap=True)
    table.add_column("Score", justify="center", no_wrap=True)
    table.add_column(Text.assemble(("away", AWAY), "  Win %  ", ("home", HOME)), justify="center")
    table.add_column("Fair odds", justify="center", no_wrap=True)
    table.add_column(f"Fav -{result.puck_line:g}", no_wrap=True)
    table.add_column("Total", justify="right", no_wrap=True)
    for line in result.total_lines:
        table.add_column(f"O {line:g}", justify="right", no_wrap=True)
    if with_market:
        table.add_column("Market", no_wrap=True)
        table.add_column("Market total", no_wrap=True)
    for game in predicted:
        projected = daily_run.project(game, result)
        home_favoured = projected.p_home >= 0.5
        row: list[RenderableType] = [
            daily_run.eastern_time(game),
            Text.assemble((game.away, "" if home_favoured else "bold"), " @ ", (game.home, "bold" if home_favoured else "")),
            f"{projected.away_goals:.1f} - {projected.home_goals:.1f}",
            WinBar(1 - projected.p_home),
            f"{daily_run.fair_odds(1 - projected.p_home)} / {daily_run.fair_odds(projected.p_home)}",
            Text.assemble(f"{projected.favourite} ", (f"{projected.favourite_minus:.0%}", "bold")),
            f"{projected.total:.2f}",
            *(f"{chance:.0%}" for _, chance in projected.overs),
        ]
        if with_market:
            row += ["-" if game.market_home is None else f"{game.home} {game.market_home:.1%}",
                    "-" if game.total_line is None else f"{game.total_line:g}: over {game.p_over:.0%}"]
        table.add_row(*row)
    return table


def _goalies(result: daily_run.DailyRun, predicted: Sequence[daily_run.DailyGame]) -> Table:
    table = _table("Starting goalies")
    table.add_column("Game", no_wrap=True)
    table.add_column("Away", style=AWAY)
    table.add_column("Home", style=HOME)
    for game in predicted:
        table.add_row(f"{game.away} @ {game.home}", *daily_run.goalie_texts(game, result.goalie_names))
    return table


def _daily_bets(result: daily_run.DailyRun) -> RenderableType:
    matchups = {game.game_id: f"{game.away} @ {game.home}" for game in result.games}
    reasons = "; ".join(sorted(set(result.flags.skipped.values())))
    if not result.flags.flagged:
        return Text.assemble(("Bets  ", "bold"), ("none flagged" + (f": {reasons}" if reasons else ""), DIM))
    table = _bets_table(result.flags.flagged, matchups, ids=False, title="Bets")
    return Group(table, Text(f"Games without bets: {reasons}", style=DIM)) if reasons else table


# --- Power rankings -----------------------------------------------------------------------------------


def power_view(result: power_run.PowerRankings, paths: Sequence[Path]) -> Group:
    """`nhl power`: the teams by overall rating, every rating 0-100, then the numbers behind them."""
    table, seasons = result.table, result.reference
    header = Group(
        Text.assemble((f"{season_label(result.season)} power rankings", "bold"), f" before {_long_date(result.day)}"),
        Facts(f"{result.played:,} games played", f"0-100 against every team-season of {_span(seasons)}, 50 average",
              f"trend since {result.trend_from}"),
    )
    width = max(_team(row.abbrev, row.name).cell_len for row in table.itertuples(index=False))
    rankings = _table(caption="Overall, offense, defense and goalies are the model's ratings; they add up to the"
                              " overall. 5v5 (share of 5v5 xG), PP, PK and discipline are context it does not use.")
    rankings.add_column("", justify="right", style=DIM, no_wrap=True, min_width=2)
    rankings.add_column("Team", no_wrap=True, min_width=width)
    for name in ("Overall", "Win % vs avg", "Offense", "Defense", "Goalies", "5v5", "PP", "PK", "Discipline", "Trend"):
        rankings.add_column(name, justify="right", no_wrap=True)
    for row in table.itertuples(index=False):
        rankings.add_row(
            str(row.rank), _team(row.abbrev, row.name), _rating(row.overall_score, bold=True), f"{row.p_win:.1%}",
            *(_rating(getattr(row, f"{name}_score")) for name in ("offense", "defense", "goalies", "five", "pp", "pk",
                                                                   "discipline")),
            _signed(round(row.trend), f"{row.trend:+.0f}") if round(row.trend) else Text("0", style=DIM),
        )
    numbers = _table("Behind the numbers", caption="Against a league-average team at a neutral site: goals scored and"
                     " allowed a game (regulation, before empty-net goals), and how much better than average each part"
                     " makes the team. Defense is its skaters: its rating less the goaltending the rating has absorbed;"
                     " goalies are its likeliest starters' goals saved above expected, at the weight the model gives"
                     " them. Each context value counts some league-average games before the team's own, as many as"
                     f" its game-to-game reliability calls for: {power_run.prior_note(result.prior_games)}.")
    numbers.add_column("", justify="right", style=DIM, no_wrap=True, min_width=2)
    numbers.add_column("Team", no_wrap=True)
    for name in ("Scores", "Allows", "Offense", "Defense", "Goalies", "5v5 xG", "PP %", "PK %", "Shorthanded"):
        numbers.add_column(name, justify="right", no_wrap=True)
    for row in table.itertuples(index=False):
        numbers.add_row(
            str(row.rank), Text(row.abbrev, style="bold"), f"{row.goals_for:.2f}", f"{row.goals_against:.2f}",
            _better(power_run.percent_better(row.offense)), _better(power_run.percent_better(row.defense, conceding=True)),
            _better(power_run.percent_better(row.goalies, conceding=True)),
            "-" if pd.isna(row.five_share) else f"{row.five_share:.1%}", f"{row.pp_pct:.1%}", f"{row.pk_pct:.1%}",
            f"{row.shorthanded:.2f}",
        )
    return _spaced(header, rankings, numbers, _written(paths[0].parent, *(path.name for path in paths)))


def _rating(value: float, *, bold: bool = False) -> Text:
    """A 0-100 score, coloured by where it stands: green toward the top, red toward the bottom."""
    if pd.isna(value):
        return Text("-", style=DIM)
    style = (f"bold {GOOD}" if value >= 85 else GOOD if value >= 65 else f"bold {BAD}" if value <= 15
             else BAD if value <= 35 else "")
    return Text(f"{value:.0f}", style=f"{style} bold".strip() if bold else style)


def _better(percent: float) -> Text:
    return _signed(round(percent, 1), f"{percent:+.1f}%")


# --- Season -----------------------------------------------------------------------------------------


def simulate_view(result: season_run.SeasonRun, outputs: Path) -> Group:
    """`nhl simulate`: each conference's teams by projected points, with their playoff odds."""
    scale = result.scale
    header = Group(
        Text.assemble((f"{season_label(result.season)} season odds", "bold"), f" from {_long_date(result.day)}"),
        Facts(f"{result.n_sims:,} simulated seasons", f"{result.played:,} of {result.scheduled:,} games played",
              f"rating spread x{scale.value:.2f}"
              + (f", fit on {scale.checks} moments of earlier seasons" if scale.checks else "")),
    )
    table = result.table.sort_values(["conference", "points_mean"], ascending=[True, False])
    team_width = max(_team(abbrev, name).cell_len for abbrev, name in zip(table["abbrev"], table["name"]))
    tables = [_odds_table(conference, rows, result.simulation.rounds, team_width)
              for conference, rows in table.groupby("conference")]
    note = Text("Proj. record: the mean final record in whole games. Proj. pts: the mean final points, and"
                " the 10th to 90th percentile. Playoffs: the chance of making them; Division: of winning the"
                " division; Cup: of winning the Stanley Cup.", style=DIM)
    return _spaced(header, *tables, note, _written(outputs, "season_sim.md", "season_sim.csv"))


def _odds_table(conference: str, rows: pd.DataFrame, rounds: int, team_width: int) -> Table:
    table = _table(f"{conference} Conference")
    table.add_column("", justify="right", style=DIM, no_wrap=True, min_width=2)
    table.add_column("Team", no_wrap=True, min_width=team_width)
    for name, width in (("GP", 2), ("Record", 8), ("Pts", 3), ("Proj. record", 12), ("Proj. pts", 9), ("10-90%", 7),
                        ("Playoffs", 8), ("Division", 8), ("Cup", 6)):
        table.add_column(name, justify="right", no_wrap=True, min_width=width,
                         style="bold" if name in ("Proj. record", "Proj. pts") else None)
    for place, row in enumerate(rows.to_dict("records"), start=1):
        table.add_row(
            str(place), _team(row["abbrev"], row["name"]), str(row["games_played"]),
            f"{row['wins']}-{row['losses']}-{row['ot_losses']}", str(row["points"]),
            season_run.projected_record(row["wins_mean"], row["losses_mean"], row["ot_losses_mean"]),
            f"{row['points_mean']:.1f}", f"{row['points_p10']:.0f}-{row['points_p90']:.0f}", _odds(row["playoffs"]),
            _odds(row[DIVISION_TITLE]), _odds(row[f"series_{rounds}"]),
        )
    return table


def _odds(p: float) -> Text:
    return Text(f"{p:.1%}", style="bold" if p >= 0.5 else DIM if p < 0.01 else "")


def simulate_backtest_view(result: season_run.SeasonBacktest, path: Path) -> Group:
    """`nhl simulate --backtest`: the fitted spreads, and the three ways of drawing ratings scored."""
    scales = _table("Rating spread, fit on earlier seasons")
    scales.add_column("Season", no_wrap=True)
    scales.add_column("Scale", justify="right", no_wrap=True)
    scales.add_column("Fit on", no_wrap=True)
    for season, scale in result.scales.items():
        scales.add_row(season_label(season), f"{scale.value:.2f}", f"{scale.checks} moments of earlier seasons"
                       if scale.checks else Text("nothing earlier to fit on", style=DIM))
    pooled = _table(f"Every season pooled ({result.n_sims:,} simulations from each moment)")
    pooled.add_column("Rating uncertainty", no_wrap=True)
    for name in ("Outside 10-90%", "Points RMSE", "Playoffs Brier", "Log loss"):
        pooled.add_column(name, justify="right", no_wrap=True)
    for variant in season_run.UNCERTAINTY_VARIANTS:
        rows = [row for row in result.rows if row.variant == variant]
        teams = sum(row.teams for row in rows)
        pooled.add_row(variant, f"{sum(row.outside for row in rows) / teams:.1%}",
                       f"{math.sqrt(sum(row.squared_error for row in rows) / teams):.2f}",
                       f"{sum(row.brier for row in rows) / teams:.4f}", f"{sum(row.log_loss for row in rows) / teams:.4f}")
    note = Text("A calibrated 10-90% band misses 20% of teams' final points.", style=DIM)
    return _spaced(scales, Group(pooled, note), _written(path.parent, path.name))


def standings_view(tables: season_run.StandingsTables) -> Group:
    """`nhl standings`: each conference's divisions and wild-card race, side by side if they fit."""
    def wild_card(place: int) -> str:
        return f"WC{place}" if place <= tables.wildcards else str(place)

    every = [team for conference in tables.conferences for _, teams in conference.divisions for team in teams]
    team_width = max((_team(team.abbrev, team.name).cell_len for team in every), default=4)  # so the tables line up
    blocks = []
    for conference in tables.conferences:
        parts = [_standings_table(division, teams, tables.division_qualifiers, str, team_width)
                 for division, teams in conference.divisions]
        parts.append(_standings_table("Wild card", conference.wild_card, tables.wildcards, wild_card, team_width))
        blocks.append(_spaced(Text(f"{conference.name} Conference".upper(), style="bold"), *parts))
    title = Text.assemble((f"{season_label(tables.season)} standings", "bold"),
                          f" before {_long_date(tables.day)} ({tables.played:,} games played)")
    note = Text(f"Lines mark the playoff places: the top {tables.division_qualifiers} of each division, then"
                f" {tables.wildcards} wild cards in each conference.", style=DIM)
    return _spaced(title, Columns(blocks, padding=(1, 4)), note)


def _standings_table(title: str, teams: Sequence[season_run.TeamStanding], line_after: int,
                     label: Callable[[int], str], team_width: int) -> Table:
    table = _table(title)
    table.add_column("", justify="right", style=DIM, no_wrap=True, min_width=3)
    table.add_column("Team", no_wrap=True, min_width=team_width)
    for name, width in (("GP", 2), ("W", 2), ("L", 2), ("OTL", 3), ("PTS", 3), ("P%", 5), ("RW", 2), ("ROW", 3),
                        ("GF", 3), ("GA", 3), ("DIFF", 4)):
        table.add_column(name, justify="right", no_wrap=True, min_width=width, style="bold" if name == "PTS" else None)
    for place, team in enumerate(teams, start=1):
        diff = team.goals_for - team.goals_against
        table.add_row(
            label(place), _team(team.abbrev, team.name), str(team.games_played), str(team.wins), str(team.losses),
            str(team.ot_losses), str(team.points),
            "-" if team.points_pct is None else f"{team.points_pct:.3f}".removeprefix("0"),
            str(team.regulation_wins), str(team.regulation_ot_wins), str(team.goals_for), str(team.goals_against),
            _signed(diff, f"{diff:+d}" if diff else "0"),
            end_section=place == line_after,
        )
    return table
