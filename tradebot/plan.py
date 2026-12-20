"""A trade plan: what to buy, at what price, when to re-check and sell, and what to do with the stocks
you already hold. It turns the ranking model the paper account follows into actions with prices and dates.

    python main.py plan                 today's buy list, and a review of the stocks you hold
    python main.py plan NVDA AAPL       the plan for particular stocks
    python main.py plan-score           how earlier plans turned out

The rules are the followed league bot's (paper_bot.follow), so a plan is what that bot would do. Its
settings were written into config.yaml (`plan`) on 2026-12-20, before the first plan:

1. Buy list: the `top_n` stocks the model scores highest on its latest scored day. Buy at the next open.
   Two guards are new and untested (the bot has neither): don't pay more than the last close plus
   `entry_limit_sigmas` typical daily moves, and leave out a stock with a serious SEC warning that is
   not resolved (the verdict's rule 1). The next best stock takes the place of one left out.
2. Re-check after the close `rebalance_days` trading days after buying. Keep what is still in the
   `top_n`; sell the rest at the next open. Sell at once if a close reaches the stop-loss price, which is
   the bot's sized stop (max_risk_per_position_pct / max_position_pct) under the price paid.
3. Your holdings (the trades logged with `log-trade`), by the same rules: sell at the next open if the
   stop-loss price is reached or the model has left the stock out of its `top_n`; otherwise keep it until
   the re-check. Above the bot's position cap (if your account's value is known), trim to the cap.
4. The estimated price at the re-check comes from the model's own past picks: for every stored score
   whose outcome is known, how far the stock moved from that day's close to the open on which it would be
   sold, in units of its typical daily move (the standard deviation of its last `vol_days` daily returns,
   times the square root of the holding days). Stocks are grouped by where the model ranked them: its
   top_n, then fifths of the list. A stock's estimate is the middle of its group's past moves, scaled by
   its own typical move, and its range the group's `range` percentiles (8 in 10 past cases inside).
5. Not a stock that might just disappear (added 2026-12-20 at the user's request, before any plan used it):
   no buy whose last close is under `min_price`, or more than `max_fall` under its highest close of the
   last three years (about 756 trading days). Both are common warning signs of a company in trouble; with
   rule 1's SEC check (bankruptcy, delisting notice, late reports, unreliable accounts) they are the
   guard. A holding that shows one gets a warning; the keep-or-sell rule is unchanged.

Position size. With `position_cap` on, the bot's cap applies (at most max_position_pct of the account in
one stock, and a holding above it is trimmed). The user turned it off for their own account on 2026-12-20:
the plan then splits the buy list into equal amounts and shows what a holding's stop-loss would cost the
whole account, but advises no trim. The paper account keeps its cap either way.

Point in time. A plan uses prices and model scores up to the latest scored close; the model's scores
come from walk-forward models trained only on earlier years (tradebot/rankmodel.py). The estimates use
only outcomes that are already known. Each plan is stored (one row per day, stock and action) and scored
later by `plan-score` on prices it could not have seen: whether the sale price fell inside its range, and
what the stock earned from the buy open to the sale open, against SPY over the same opens.

The model has not passed its own test, so a plan is the project's best guess, not a proven edge. The
plan says so at the top, with the model's record. Research, not advice: nothing here sends an order.
"""
from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from datetime import datetime, time

import numpy as np
import pandas as pd

BUCKETS = ["top", "1", "2", "3", "4", "5"]
MARKET_OPEN = time(9, 30)
THREE_YEARS = 756                    # trading days, for rule 5


def bucket_words(bucket: str, top_n: int) -> str:
    return {"top": f"the model's top {top_n}", "1": f"the top fifth (outside the top {top_n})",
            "2": "the second fifth", "3": "the middle fifth", "4": "the fourth fifth",
            "5": "the bottom fifth"}[bucket]


def bucket_of(rank: int, n: int, top_n: int) -> str:
    """Where a stock sits in the day's list: the top_n, else its fifth (1 = highest scores)."""
    if rank <= top_n:
        return "top"
    return str(min(5, max(1, int(np.ceil(rank / n * 5)))))


# ---------------------------------------------------------------- estimates from past picks

@dataclass
class Calibration:
    horizon: int
    first: str | None                          # the first and last decision days with a known outcome
    last: str | None
    buckets: dict[str, dict] = field(default_factory=dict)   # bucket -> {cases, low, mid, high, up}

    def estimate(self, bucket: str, close: float, sigma: float) -> dict | None:
        """The estimated sale price and range for a stock at `close` with typical daily move `sigma`."""
        b = self.buckets.get(bucket)
        if not b or not b["cases"] or not np.isfinite(sigma) or sigma <= 0 or not np.isfinite(close):
            return None
        scale = sigma * np.sqrt(self.horizon)
        price = {k: max(close * (1 + b[k] * scale), 0.0) for k in ("low", "mid", "high")}
        return {**price, "up": b["up"], "cases": b["cases"]}


def moves(opens: pd.DataFrame, closes: pd.DataFrame, horizon: int, vol_days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(each day's move to the sale open, in typical daily moves; the typical daily move itself).

    A decision after day t's close buys at t+1's open and is re-checked `horizon` trading days later,
    so the sale is at the open of t+1+horizon. The move is measured from t's close, the last price the
    plan can show."""
    sigma = closes.pct_change(fill_method=None).rolling(vol_days, min_periods=vol_days).std()
    move = opens.shift(-(1 + horizon)) / closes - 1
    return move / (sigma * np.sqrt(horizon)), sigma


def calibrate(scores: pd.DataFrame, opens: pd.DataFrame, closes: pd.DataFrame, horizon: int, top_n: int,
              vol_days: int, quantiles: tuple[float, float]) -> Calibration:
    """Past moves of the model's picks, grouped by rank (see the module docstring, rule 4)."""
    z, _ = moves(opens, closes, horizon, vol_days)
    z = z.reindex(index=scores.index, columns=scores.columns)
    ranks = scores.rank(axis=1, ascending=False, method="first")
    n = scores.notna().sum(axis=1)
    fifth = np.ceil(ranks.div(n.replace(0, np.nan), axis=0) * 5).clip(1, 5)
    known = np.isfinite(z.to_numpy()) & scores.notna().to_numpy()
    is_top = (ranks <= top_n).to_numpy()
    days = scores.index[known.any(axis=1)]
    cal = Calibration(horizon, days.min().strftime("%Y-%m-%d") if len(days) else None,
                      days.max().strftime("%Y-%m-%d") if len(days) else None)
    zv, fv = z.to_numpy(), fifth.to_numpy()
    for bucket in BUCKETS:
        mask = known & (is_top if bucket == "top" else (~is_top & (fv == int(bucket))))
        values = zv[mask]
        if len(values) == 0:
            cal.buckets[bucket] = {"cases": 0}
            continue
        low, mid, high = np.quantile(values, [quantiles[0], 0.5, quantiles[1]])
        cal.buckets[bucket] = {"cases": int(len(values)), "low": float(low), "mid": float(mid),
                               "high": float(high), "up": float((values > 0).mean())}
    return cal


# ---------------------------------------------------------------- trading days

def entry_session(sessions: list[str], as_of: str, now_ny: datetime) -> str | None:
    """The first open the plan can still be acted on: after the plan's close and not already past."""
    today = now_ny.date().isoformat()
    for s in sorted(sessions):
        if s <= as_of or s < today or (s == today and now_ny.time() >= MARKET_OPEN):
            continue
        return s
    return None


def session_after(sessions: list[str], start: str | None, k: int) -> str | None:
    """The trading day `k` sessions after `start` (k = 0 is `start` itself)."""
    days = sorted(sessions)
    if start is None or start not in days:
        return None
    i = days.index(start) + k
    return days[i] if i < len(days) else None


def weekdays(after: str, count: int) -> list[str]:
    """Weekdays after a date: a stand-in for the exchange calendar when it can't be read (no holidays)."""
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range(pd.Timestamp(after) + pd.Timedelta(days=1), periods=count)]


# ---------------------------------------------------------------- your holdings

@dataclass
class Holding:
    ticker: str
    qty: float
    avg_cost: float
    first_bought: str


def holdings(conn, account: str) -> list[Holding]:
    """Shares held per stock from the logged trades, at average cost (a sale doesn't change the average)."""
    rows = conn.execute("SELECT ts, UPPER(symbol), side, qty, price FROM trades WHERE account = ? AND qty IS NOT NULL "
                        "AND price IS NOT NULL ORDER BY ts, id", (account,)).fetchall()
    book: dict[str, list] = {}
    for ts, sym, side, qty, price in rows:
        held = book.setdefault(sym, [0.0, 0.0, ts[:10]])      # shares, cost, first bought
        if side == "buy":
            if held[0] <= 1e-9:
                held[:] = [0.0, 0.0, ts[:10]]
            held[0] += qty
            held[1] += qty * price
        else:
            avg = held[1] / held[0] if held[0] > 1e-9 else 0.0
            held[0] -= qty
            held[1] -= qty * avg
    return [Holding(sym, q, c / q, first) for sym, (q, c, first) in sorted(book.items()) if q > 1e-9]


# ---------------------------------------------------------------- one stock's plan

@dataclass
class Settings:
    model: str
    bot: str
    top_n: int
    horizon: int                     # trading days between re-checks
    stop_pct: float                  # sell this far under the price paid
    cap: float | None                # most of the account in one stock; None = no per-stock limit
    limit_sigmas: float
    account_value: float | None = None
    min_price: float = 0.0           # rule 5: no buy under this price
    max_fall: float | None = None    # rule 5: no buy this far under its 3-year high


def disappear_risk(last_close: float | None, high_3y: float | None, s: Settings) -> str:
    """Rule 5: a warning sign that the company may be failing, in words, or "" if none."""
    if last_close is None or not np.isfinite(last_close):
        return ""
    if s.min_price and last_close < s.min_price:
        return (f"its price (${last_close:,.2f}) is under ${s.min_price:g}; shares this cheap are more often "
                "companies in trouble")
    if s.max_fall and high_3y and np.isfinite(high_3y) and last_close < high_3y * (1 - s.max_fall):
        return (f"it is {1 - last_close / high_3y:.0%} under its highest close of the last 3 years "
                f"(${high_3y:,.2f}); a fall of more than {s.max_fall:.0%} is a common sign of a company in trouble")
    return ""


@dataclass
class StockPlan:
    ticker: str                      # today's ticker
    model_symbol: str | None         # the model's (2015) ticker
    kind: str                        # buy | keep | sell | look (asked about: not a buy, not held) | none (no rule)
    action: str
    why: str
    rank: int | None = None
    n: int | None = None
    last_close: float | None = None
    sigma: float | None = None
    limit: float | None = None
    stop: float | None = None
    est: dict | None = None
    qty: float | None = None
    avg_cost: float | None = None
    size: str = ""
    notes: list[str] = field(default_factory=list)


def make_plan(ticker: str, model_symbol: str | None, rank: int | None, n: int | None, last_close: float | None,
              sigma: float | None, s: Settings, cal: Calibration, holding: Holding | None = None,
              barred: str = "", high_3y: float | None = None, replaces: bool = False) -> StockPlan:
    """Apply the rules (module docstring) to one stock. `barred`: why it may not be bought (e.g. an SEC
    warning). `high_3y`: its highest close of the last three years, for rule 5. `replaces`: it is below the
    top_n but takes the place of a higher stock left out of the buy list (rule 1)."""
    p = StockPlan(ticker, model_symbol, "look", "", "", rank, n, last_close, sigma)
    have_price = last_close is not None and np.isfinite(last_close)
    risk = disappear_risk(last_close, high_3y, s)
    ranked = rank is not None and n
    if ranked and have_price and sigma is not None:
        p.est = cal.estimate(bucket_of(rank, n, s.top_n), last_close, sigma)
    where = f"the model ranks it #{rank} of {n}" if ranked else "the model does not score it (not in its list of stocks)"

    if holding is not None:
        p.qty, p.avg_cost = holding.qty, holding.avg_cost
        p.stop = holding.avg_cost * (1 - s.stop_pct)
        if have_price and last_close <= p.stop:
            p.kind, p.action = "sell", "SELL at the next open"
            p.why = (f"its last close (${last_close:,.2f}) is at or under the stop-loss price (${p.stop:,.2f}, "
                     f"{s.stop_pct:.1%} under your average cost)")
        elif not ranked:
            p.kind, p.action = "none", "NO KEEP-OR-SELL RULE"
            p.why = f"{where}, so only the stop-loss applies: sell if it closes at or under ${p.stop:,.2f}"
        elif rank <= s.top_n:
            p.kind, p.action = "keep", "KEEP until the re-check"
            p.why = f"{where}, inside the top {s.top_n} the rule holds"
        else:
            p.kind, p.action = "sell", "SELL at the next open"
            p.why = (f"{where}; the rule holds only the top {s.top_n}, so {s.bot} would not hold it. "
                     f"If you keep it anyway, the stop-loss is ${p.stop:,.2f} and the next re-check is below")
        if risk:
            p.notes.append(f"Warning sign of a company in trouble: {risk}.")
        if s.account_value and have_price:
            weight = holding.qty * last_close / s.account_value
            if s.cap is None:
                p.size = (f"it is {weight:.0%} of your ${s.account_value:,.0f} account (you chose no per-stock limit). "
                          f"A fall to the stop-loss would cost about {_money(holding.qty * (last_close - p.stop))}, "
                          f"{holding.qty * (last_close - p.stop) / s.account_value:.0%} of the account")
            elif weight > s.cap + 1e-9:
                most = int(s.cap * s.account_value // last_close)
                p.size = (f"it is {weight:.0%} of your account, over the {s.cap:.0%} cap: to stay within it hold at "
                          f"most {most} shares (sell {holding.qty - most:g})")
            else:
                p.size = f"it is {weight:.1%} of your account, within the {s.cap:.0%} cap"
        return p

    if have_price:
        p.limit = last_close + s.limit_sigmas * sigma * last_close if sigma is not None and np.isfinite(sigma) else None
        p.stop = last_close * (1 - s.stop_pct)
    barred = barred or (f"left out so as not to buy a stock that might disappear: {risk}" if risk else "")
    if ranked and (rank <= s.top_n or replaces) and not barred and have_price:
        p.kind, p.action = "buy", "BUY at the next open"
        p.why = f"{where}, inside the top {s.top_n}" if rank <= s.top_n else \
            f"{where}; it takes the place of a higher stock left out"
    else:
        p.kind, p.action = "look", "NOT A BUY today"
        p.why = barred or where + (f"; the rule buys only the top {s.top_n}" if ranked else "")
    if s.account_value and have_price and p.kind == "buy":
        dollars = buy_amount(s)
        p.size = (f"about ${dollars:,.0f} ({dollars / s.account_value:.0%} of your account), "
                  f"{dollars / (p.limit or last_close):.2f} shares at the most-to-pay price")
    return p


def buy_amount(s: Settings) -> float:
    """Dollars per stock on the buy list: an equal share of the account, never above the cap if there is one."""
    equal = s.account_value / s.top_n
    return min(equal, s.cap * s.account_value) if s.cap else equal


# ---------------------------------------------------------------- the model's record

def model_row(report: str, model: str) -> dict | None:
    """The model's row of reports/model_test_report.md's results table."""
    for line in report.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 9 and cells[0] == model and cells[1].isdigit():
            try:
                return {"days": int(cells[1]), "ic": float(cells[2]), "t_ic": float(cells[3]),
                        "net": cells[6], "t_net": float(cells[7])}
            except ValueError:
                return None
    return None


# ---------------------------------------------------------------- the plan as text

@dataclass
class Plan:
    as_of: str                       # the latest close the plan uses
    made: str                        # when, New York time
    settings: Settings
    cal: Calibration
    record: dict | None
    min_t: float
    entry: str | None                # the open to act at
    recheck: str | None              # the close after which bought stocks are re-checked
    sell_on: str | None              # the open a re-checked stock is sold at
    calendar_note: str = ""
    holdings: list[StockPlan] = field(default_factory=list)
    buys: list[StockPlan] = field(default_factory=list)
    asked: list[StockPlan] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _money(x) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"${x:,.2f}"


def _wrap(text: str, width: int, lead: str = "  ", more: str = "    ") -> str:
    return textwrap.fill(text, width, initial_indent=lead, subsequent_indent=more)


def _trust(plan: Plan) -> str:
    s, r = plan.settings, plan.record
    if r is None:
        return (f"How much to trust it: unknown. The model has no test report yet (python main.py model-test). "
                "Research, not advice.")
    passed = r["t_ic"] >= plan.min_t and r["t_net"] >= plan.min_t
    return (f"How much to trust it: in its walk-forward test ({r['days']} days, every score from a model trained "
            f"only on earlier years) its top {s.top_n} beat holding every stock equally by {r['net']} a year after "
            f"costs (t = {r['t_net']:+.2f}), and its ranking skill had t = {r['t_ic']:+.2f}. A t of {plan.min_t:g} "
            + ("would be convincing, and it has passed." if passed else
               f"would be convincing. It has NOT passed, so this is the project's best guess, not a proven edge.")
            + " Research, not advice.")


def _estimate_line(p: StockPlan, plan: Plan) -> str:
    if not p.est:
        return "no estimate (too little price history)"
    when = f"the open on {plan.sell_on}" if plan.sell_on else "the re-check"
    return (f"about {_money(p.est['mid'])} at {when}; 8 in 10 past cases ended between {_money(p.est['low'])} "
            f"and {_money(p.est['high'])}. Past chance of being above the last close: {p.est['up']:.0%}")


def _stock_block(p: StockPlan, plan: Plan, width: int) -> list[str]:
    lines = [f"{p.ticker}: {p.action}"]
    lines.append(_wrap("Why: " + p.why + ".", width))
    if p.qty is not None:
        gain = (p.last_close / p.avg_cost - 1) if p.last_close else np.nan
        lines.append(_wrap(f"You hold {p.qty:g} shares at an average {_money(p.avg_cost)}; last close "
                           f"{_money(p.last_close)} ({gain:+.1%}, {_money(p.qty * (p.last_close - p.avg_cost))}).", width))
        lines.append(_wrap(f"Stop-loss: sell if a close reaches {_money(p.stop)} ({plan.settings.stop_pct:.1%} under "
                           "your average cost).", width))
    else:
        lines.append(_wrap(f"Last close {_money(p.last_close)}.", width))
        if p.kind == "buy":
            lines.append(_wrap(f"Buy at the open on {plan.entry or 'the next trading day'}, paying at most "
                               f"{_money(p.limit)} (a limit order; skip it if it opens higher). Stop-loss: sell if a "
                               f"close falls {plan.settings.stop_pct:.1%} under what you paid (about "
                               f"{_money(p.stop)} if you pay the last close).", width))
    if p.kind in ("buy", "keep") or (p.qty is not None and p.kind == "sell"):
        if plan.recheck:
            lines.append(_wrap(f"Re-check after the close on {plan.recheck}: keep it if it is still in the top "
                               f"{plan.settings.top_n}, otherwise sell at the open on {plan.sell_on}.", width))
    lines.append(_wrap("Estimated price: " + _estimate_line(p, plan) + ".", width))
    if p.size:
        lines.append(_wrap("Size: " + p.size + ".", width))
    for note in p.notes:
        lines.append(_wrap("Note: " + note, width))
    return lines


def render(plan: Plan, width: int = 100) -> str:
    s = plan.settings
    lines = [f"TRADE PLAN on prices up to {plan.as_of} (made {plan.made})", "",
             _wrap(f"Model: {s.model}, the one the paper account follows ({s.bot}): hold the {s.top_n} stocks it "
                   f"scores highest, buy at the next open, re-check every {s.horizon} trading days, and sell at a "
                   f"{s.stop_pct:.1%} stop-loss or when a stock leaves the top {s.top_n}.", width, "", ""),
             _wrap(_trust(plan), width, "", ""), ""]
    if plan.calendar_note:
        lines += [_wrap(plan.calendar_note, width, "", ""), ""]
    for note in plan.notes:
        lines += [_wrap("Note: " + note, width, "", "")]
    if plan.notes:
        lines.append("")

    if plan.holdings:
        lines.append("YOUR HOLDINGS")
        for p in plan.holdings:
            lines += ["  " + l for l in _stock_block(p, plan, width - 2)] + [""]
    if plan.asked:
        lines.append("THE STOCKS YOU ASKED ABOUT")
        for p in plan.asked:
            lines += ["  " + l for l in _stock_block(p, plan, width - 2)] + [""]
    if plan.buys:
        lines.append(f"BUY LIST for the open on {plan.entry or 'the next trading day'} "
                     f"({len(plan.buys)} stocks, equal amounts" + (f", at most {s.cap:.0%} of your account each)"
                                                                   if s.cap else ")"))
        head = f"  {'rank':>4}  {'ticker':<7}{'last close':>11}{'pay at most':>13}{'stop ~':>11}{'estimate':>11}   8 in 10 past cases"
        lines += [head, "  " + "-" * (len(head) - 2)]
        for p in plan.buys:
            est = p.est or {}
            rng = f"{_money(est.get('low'))} - {_money(est.get('high'))}" if est else "n/a"
            lines.append(f"  {p.rank:>4}  {p.ticker:<7}{_money(p.last_close):>11}{_money(p.limit):>13}"
                         f"{_money(p.stop):>11}{_money(est.get('mid')):>11}   {rng}")
        lines += ["",
                  _wrap(f"How to use it: buy each at the open on {plan.entry or 'the next trading day'} with a limit "
                        f"order at 'pay at most'. Sell any whose close reaches its stop ({s.stop_pct:.1%} under what "
                        f"you paid). After the close on {plan.recheck or 'the re-check day'}, run this again: keep "
                        f"the ones still on the list and sell the rest at the open on {plan.sell_on or 'the next day'}. "
                        "'estimate' is the middle of past outcomes at that open. Of past top "
                        f"{s.top_n} picks, {plan.cal.buckets.get('top', {}).get('up', float('nan')):.0%} were above "
                        "their last close by then.", width, "  ", "  ")]
        if s.account_value:
            lines.append(_wrap(f"With an account of ${s.account_value:,.0f}: about ${buy_amount(s):,.0f} in each "
                               "(fractional shares if your broker allows them).", width, "  ", "  "))
        else:
            lines.append(_wrap("Set plan.account_value in config.yaml (or pass --account) to see dollar amounts.",
                               width, "  ", "  "))
        lines.append("")
    if plan.skipped:
        lines.append("Left out of the buy list")
        lines += [_wrap(x, width) for x in plan.skipped] + [""]

    c = plan.cal
    top = c.buckets.get("top", {})
    lines.append("Where the estimates come from")
    lines.append(_wrap(
        f"The model's own past scores from {c.first} to {c.last} (walk-forward: each from a model trained only on "
        f"earlier years). For each stock and day: its move from that close to the open {c.horizon} trading days "
        f"after buying, in units of its typical daily move. Stocks are grouped by rank; a stock's estimate is its "
        f"group's middle move, scaled by its own typical move. The top {s.top_n} group has "
        f"{top.get('cases', 0):,} past cases, and {top.get('up', float('nan')):.0%} of them ended above the last "
        "close. The ranges are wide because a week's move is mostly noise; the model's edge, if it has one, is "
        "small next to it.", width))
    lines.append(_wrap("Stored for `plan-score`, which checks later whether 8 in 10 sale prices really fell inside "
                       "their ranges, and what each kind of action earned against SPY.", width))
    return "\n".join(lines)


# ---------------------------------------------------------------- stored plans and their scores

def save(conn, plan: Plan, ts_utc: str) -> int:
    rows = []
    for p in [*plan.holdings, *plan.asked, *plan.buys]:
        est = p.est or {}
        rows.append((ts_utc, plan.as_of, plan.settings.model, p.ticker, p.model_symbol, p.kind, p.rank, p.n,
                     p.last_close, plan.entry, plan.recheck, plan.sell_on, p.limit, p.stop,
                     est.get("low"), est.get("mid"), est.get("high"), p.qty, p.avg_cost))
    cur = conn.executemany(
        "INSERT OR IGNORE INTO plans (ts, as_of, model, ticker, model_symbol, kind, rank, n, last_close, entry, "
        "recheck, sell_on, limit_price, stop, est_low, est_mid, est_high, qty, avg_cost) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    conn.commit()
    return cur.rowcount


def _open_on_or_after(opens: pd.Series, day: str | None) -> tuple[str | None, float]:
    if day is None:
        return None, np.nan
    later = opens[opens.index >= pd.Timestamp(day)].dropna()
    return (later.index[0].strftime("%Y-%m-%d"), float(later.iloc[0])) if len(later) else (None, np.nan)


def score(conn, opens_for, benchmark_opens: pd.Series) -> pd.DataFrame:
    """How stored plans turned out, one row per kind of action.

    opens_for(model_symbol or ticker) -> daily opens. A plan is scored once the open it would sell at has
    happened. 'earned' is from the buy open to the sale open (for 'sell', what selling gave up), minus the
    benchmark over the same opens. A buy that opened above its limit counts as not bought.
    """
    rows = pd.read_sql_query("SELECT * FROM plans", conn)
    out = []
    for r in rows.itertuples():
        opens = opens_for(r.model_symbol or r.ticker)
        if opens is None or opens.empty or not r.sell_on:
            continue
        entry_day, entry = _open_on_or_after(opens, r.entry)
        sale_day, sale = _open_on_or_after(opens, r.sell_on)
        if sale_day is None or entry_day is None or sale_day < r.sell_on:
            continue
        _, b_in = _open_on_or_after(benchmark_opens, entry_day)
        _, b_out = _open_on_or_after(benchmark_opens, sale_day)
        skipped = bool(r.kind == "buy" and r.limit_price and entry > r.limit_price)
        has_range = r.est_low is not None and np.isfinite(r.est_low)
        out.append({"kind": r.kind, "skipped": skipped,
                    "earned": np.nan if skipped else sale / entry - 1 - (b_out / b_in - 1),
                    "inside": (r.est_low <= sale <= r.est_high) if has_range else np.nan,
                    "above_mid": (sale > r.est_mid) if has_range else np.nan})
    if not out:
        return pd.DataFrame(columns=["action", "plans scored", "not bought (opened above the limit)",
                                     "earned vs benchmark (average)", "sale price inside its range",
                                     "sale price above the estimate"])
    df = pd.DataFrame(out)
    table = df.groupby("kind").agg(scored=("kind", "size"), skipped=("skipped", "sum"), earned=("earned", "mean"),
                                   inside=("inside", "mean"), above=("above_mid", "mean")).reset_index()
    return table.rename(columns={"kind": "action", "scored": "plans scored",
                                 "skipped": "not bought (opened above the limit)",
                                 "earned": "earned vs benchmark (average)", "inside": "sale price inside its range",
                                 "above": "sale price above the estimate"})


def now_new_york() -> datetime:
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("America/New_York"))
