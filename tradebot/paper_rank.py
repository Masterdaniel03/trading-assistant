"""The paper account following our own ranking model: it copies one league rank bot.

`paper_bot.follow` in config.yaml names a league rank bot (for example
`rank-gbm-sized`). The paper account then holds what that bot holds by its
rules: the `top_n` stocks its model scores highest, equal weight under the
bot's position cap, re-picked every `rebalance_days` trading days on the same
days as the league bot, with the bot's stop-loss and cooldown. Between re-picks
only stop-loss exits are traded. The bot's live record in the league and the
paper account's record can then be compared: the gap is what real fills cost.

Point in time:
* The scores for day t come from a model trained only on earlier years and
  use prices up to t's close (tradebot/rankmodel.py).
* The decision is made after that close and the orders fill at the next open,
  like every order of the paper bot.
* Without scores and model prices for the latest finished session, nothing is
  bought or re-picked: only stop-loss exits go through (the stale-data guard).

Tickers. The model reads prices by the tickers of 2015, which Alpaca follows
through later renames; orders need today's ticker. The map comes from
universes/sp500_2016_tickers_today.csv (scripts/build_tickers_today.py).
Before buying, the paper bot checks again that the shares it is about to
order move exactly like the model's price series over the last few days
(same_shares). A stock that fails, or has no known ticker today, is skipped,
the next best one takes its place, and the log says so.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd

from tradebot import db

LAST_PICK = "paper_rank_last_pick"   # settings key: the session of the paper account's last re-pick
SPARE = 15                           # candidates checked beyond top_n, to replace skipped ones
CHECK_DAYS = 10                      # calendar days of closes compared by same_shares


# ---------------------------------------------------------------- which bot

def followed_bot(cfg: dict, name: str):
    """The league rank bot named by paper_bot.follow, with its merged risk settings."""
    from tradebot.league import load_bots
    bots = {bot.name: bot for bot in load_bots(cfg)}
    if name not in bots:
        raise ValueError(f"paper_bot.follow is {name!r}, but no league bot has that name "
                         f"(options: {', '.join(sorted(bots))}).")
    bot = bots[name]
    if not bot.model:
        raise ValueError(f"paper_bot.follow must name a rank bot (one with a `model`); {name!r} is a "
                         f"rule bot. To follow a rule strategy, set paper_bot.strategy and remove `follow`.")
    return bot


# ---------------------------------------------------------------- tickers

def read_ticker_map(path: str | Path | None) -> dict[str, str]:
    """2015 ticker -> the ticker it trades under today. Missing file: an empty map."""
    if not path or not Path(path).exists():
        return {}
    table = pd.read_csv(path, comment="#", dtype=str)
    return {row.symbol.strip().upper(): row.today.strip().upper() for row in table.itertuples()}


def same_shares(model: pd.Series, broker: pd.Series, level_tol: float = 0.05,
                drift_tol: float = 0.003, min_days: int = 3) -> bool:
    """True if two close series (indexed by date) are the same shares.

    The ratio of the two closes must stay near 1 (within `level_tol`) and
    flat from day to day (within `drift_tol`), except for at most one step.
    A different company's shares drift apart a little every day. The same
    shares can differ by a constant factor, when one copy of the history has
    been adjusted for a dividend and the other not yet; where the adjustment
    starts, the ratio steps once (by about the dividend, around 1%) and is
    flat on both sides of the step.
    """
    joined = pd.concat([model, broker], axis=1, keys=["model", "broker"], sort=True).dropna()
    joined = joined[(joined > 0).all(axis=1)]
    if len(joined) < min_days:
        return False
    ratio = joined["broker"] / joined["model"]
    steps = (ratio / ratio.shift(1) - 1).dropna().abs()
    return bool(abs(ratio.iloc[-1] - 1) <= level_tol and (steps <= level_tol).all()
                and (steps > drift_tol).sum() <= 1)


def today_closes(tickers: list[str], start: str, key: str, secret: str) -> pd.DataFrame:
    """Closes under today's tickers (no `asof`), as a (dates x tickers) table."""
    from tradebot.modeldata import fetch_bars
    bars = fetch_bars(tickers, start, key, secret, asof=None)
    if bars.empty:
        return pd.DataFrame()
    return bars.pivot(index="date", columns="symbol", values="close")


# ---------------------------------------------------------------- when to re-pick

def pick_days(days: list[str], scored: set[str], start: str, rebalance_days: int) -> list[str]:
    """The days the league bot re-picks, by its own rule (league.simulate).

    From the first trading day on or after `start`, it picks on a day with
    scores when it has not picked yet, or when `rebalance_days` trading days
    have passed since its last pick.
    """
    out, last = [], None
    for i, day in enumerate(d for d in days if d >= start):
        if day in scored and (last is None or i - last >= rebalance_days):
            out.append(day)
            last = i
    return out


def sessions_between(days: list[str], earlier: str, later: str) -> int:
    """Trading days after `earlier` up to and including `later`."""
    return sum(1 for d in days if earlier < d <= later)


# ---------------------------------------------------------------- the decision

@dataclass
class RankPlan:
    day: str | None                       # the close the decision is made after
    repick: bool = False
    why: str = ""
    targets: dict[str, float] = field(default_factory=dict)    # today's ticker -> 1.0 (or 0.0 to close)
    close_unlisted: bool = False
    picks: list[tuple[str, str, float]] = field(default_factory=list)   # (2015 ticker, today's, score)
    skipped: list[str] = field(default_factory=list)


def model_state(mconn, model: str, start: str) -> tuple[list[str], set[str], str | None]:
    """(the model database's trading days from `start`, days with scores, latest scored day)."""
    days = [d for (d,) in mconn.execute("SELECT DISTINCT date FROM prices WHERE date >= ? ORDER BY date",
                                        (start,))]
    scored = {d for (d,) in mconn.execute("SELECT DISTINCT date FROM model_scores WHERE model = ?", (model,))}
    return days, scored, max(scored) if scored else None


def plan(conn, mconn, bot, held: dict[str, float], stops: set[str], expected: str | None,
         ticker_map: dict[str, str], closes_today: Callable[[list[str], str], pd.DataFrame],
         stale: bool) -> RankPlan:
    """What the paper account should hold after today's close, by the followed bot's rules.

    held:   today's ticker -> $ value held in the paper account
    stops:  today's tickers whose stop-loss fired at this run
    closes_today(tickers, start) -> closes under today's tickers (for same_shares)
    stale:  the model's prices or scores are behind; no re-pick, only stop-loss exits
    """
    start = bot.start or "1900-01-01"
    days, scored, last_scored = model_state(mconn, bot.model, start)
    day = last_scored
    result = RankPlan(day=day)
    exits = {sym: 0.0 for sym in stops}

    previous = db.get_setting(conn, LAST_PICK)
    if stale or day is None:
        result.why = "no re-pick: the model's prices or scores are not up to date"
        result.targets = exits
        return result
    schedule = set(pick_days(days, scored, start, bot.rebalance_days))
    if previous is None:
        result.repick, result.why = True, "first run following this bot"
    elif day in schedule:
        result.repick, result.why = True, f"a re-pick day for {bot.name} (every {bot.rebalance_days} trading days)"
    elif previous < day and sessions_between(days, previous, day) >= bot.rebalance_days:
        result.repick, result.why = True, (f"catching up: the last re-pick was {previous}, "
                                           f"{bot.rebalance_days} or more trading days ago")
    else:
        last = max((d for d in schedule if d <= day), default=None)
        left = bot.rebalance_days - (sessions_between(days, last, day) if last else 0)
        result.why = f"between re-picks: only stop-loss exits. Next re-pick in {left} trading day(s)"
        result.targets = exits
        return result

    # Re-pick: the best scores of the day, leaving out stocks under a stop-loss or its cooldown.
    scores = pd.Series(dict(mconn.execute("SELECT symbol, score FROM model_scores WHERE model = ? AND date = ?",
                                          (bot.model, day)))).sort_values(ascending=False, kind="stable")
    cooldown = int(bot.risk["stop_cooldown_bars"])
    barred = set(stops)
    for sym in {*ticker_map.values(), *held}:
        stopped = db.last_stop_date(conn, sym)
        if stopped and sessions_between(days, stopped, day) < cooldown:
            barred.add(sym)
    candidates = []
    for sym, score in scores.items():
        today = ticker_map.get(sym)
        if today is None:
            result.skipped.append(f"{sym}: no known ticker today")
            continue
        if today in barred:
            result.skipped.append(f"{sym} ({today}): stop-loss cooldown")
            continue
        candidates.append((sym, today, float(score)))
        if len(candidates) >= bot.top_n + SPARE:
            break

    check_from = (pd.Timestamp(day) - pd.Timedelta(days=CHECK_DAYS)).strftime("%Y-%m-%d")
    theirs = closes_today(sorted({t for _, t, _ in candidates}), check_from)
    ours = {sym: db.load_close(mconn, sym) for sym, _, _ in candidates}
    for sym, today, score in candidates:
        if len(result.picks) >= bot.top_n:
            break
        mine = ours[sym][ours[sym].index >= pd.Timestamp(check_from)]
        other = (theirs[today].dropna() if today in theirs else pd.Series(dtype=float))
        other.index = pd.to_datetime(other.index)
        if not same_shares(mine, other):
            result.skipped.append(f"{sym} ({today}): its price under {today} does not match the model's, "
                                  "so the ticker may now belong to another company")
            continue
        result.picks.append((sym, today, score))
    result.targets = {today: 1.0 for _, today, _ in result.picks}
    result.close_unlisted = True
    return result
