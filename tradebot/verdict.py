"""A verdict on one stock: what every part of the project says, how much each part has proven,
and what the company's own SEC filings warn about.

    python main.py verdict NVDA
    python main.py verdict-score

The verdict follows fixed rules, written into config.yaml (`verdict`) on 2026-12-07 before the first one:

1. A serious warning in the company's SEC filings within `flag_days` that is not resolved -> "hold off".
   Serious: a notice that the quarterly or annual report will be late (NT 10-Q, NT 10-K), resolved once
   the late report is filed; an 8-K saying earlier financial statements can no longer be relied on
   (item 4.02), resolved by an amended report; bankruptcy (1.03); a delisting notice (3.01). While a
   company's own numbers are in doubt, no signal built on its prices or reports can be trusted on it.
2. Otherwise only signals that passed their own pre-registered test decide: "buy" or "avoid" by their
   net lean, "no clear answer" if they cancel out. The ranking models are variations of one idea and
   mostly agree, so together they cast one vote (the sign of their summed lean), not one each.
3. Otherwise "no clear answer". The lean of the unproven signals is shown for information only.

A signal counts as proven when its test passed: a ranking model when both its ranking skill and its
top-25 return after costs reach t >= `min_t` in reports/model_test_report.md; the earnings-release
notes when events-score's pass mark is met. The trend rule and the daily research notes have no
pass mark, so they never decide.

Point in time. A verdict uses prices up to the latest stored close, model scores of that day, notes
written before it, and SEC filings accepted before it was written. It is scored (`verdict-score`) from
the first close it could have traded at, minus SPY over the same days: the first close after its
price date and after the moment it was written (a verdict written at 8 pm may use news from 6 pm, so
that day's 4 pm close is too early). The LLM is involved only through the research note it may ask
for; the rules themselves are plain code, so every verdict can be traced to its facts.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from tradebot import db

# Plain-English names for the filings that matter here.
LATE_REPORTS = {"NT 10-Q": ("a notice that its quarterly report will be late", "10-Q", "the late quarterly report is filed"),
                "NT 10-K": ("a notice that its annual report will be late", "10-K", "the late annual report is filed")}
SERIOUS_ITEMS = {"4.02": ("a statement that earlier financial reports can no longer be relied on",
                          "corrected financial reports are filed"),
                 "1.03": ("a bankruptcy or receivership", "the bankruptcy is resolved"),
                 "3.01": ("a notice of delisting, or of failing a listing rule", "the listing problem is resolved")}
NOTABLE_ITEMS = {"4.01": "a change of auditor", "5.02": "a director or officer leaving or joining",
                 "1.05": "a material cybersecurity incident", "2.06": "a material write-down (impairment)"}
LEAN_WORD = {1: "buy", 0: "neither", -1: "avoid"}
NEW_YORK = ZoneInfo("America/New_York")
MARKET_CLOSE_HOUR = 16


@dataclass
class Warning:
    date: str
    form: str
    what: str
    serious: bool
    resolved: str | None = None      # how it was resolved, if it was
    wait_for: str | None = None      # what would resolve it


@dataclass
class Signal:
    name: str
    says: str
    lean: int                        # +1 buy, 0 neither, -1 avoid
    proven: bool
    record: str                      # how much it has proven, in words
    available: bool = True


@dataclass
class Verdict:
    ticker: str
    company: str
    as_of: str                       # the latest close the verdict uses
    verdict: str                     # hold off | buy | avoid | no clear answer
    reason: str
    signals: list[Signal] = field(default_factory=list)
    warnings: list[Warning] = field(default_factory=list)
    facts: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    changes: list[str] = field(default_factory=list)
    size: str = ""

    @property
    def lean(self) -> int:
        """Net lean of the unproven votes (information only)."""
        return sum(lean for _, lean, proven in votes(self.signals) if not proven)

    @property
    def proven_lean(self) -> int:
        return sum(lean for _, lean, proven in votes(self.signals) if proven)


def votes(signals: list[Signal]) -> list[tuple[str, int, bool]]:
    """(name, lean, proven) per vote. Available signals only. The ranking models vote together, one
    vote for the proven ones and one for the rest: they share inputs and mostly agree, so counting each
    would let one idea outvote the others."""
    out, models = [], {True: [], False: []}
    for s in signals:
        if not s.available:
            continue
        if s.name.endswith("ranking model"):
            models[s.proven].append(s)
        else:
            out.append((s.name, s.lean, s.proven))
    for proven, group in models.items():
        if group:
            names = ", ".join(s.name.removesuffix(" ranking model") for s in group)
            out.insert(0, (f"ranking models ({names})", int(np.sign(sum(s.lean for s in group))), proven))
    return out


# ---------------------------------------------------------------- SEC filings

def _filings(doc: dict | None) -> pd.DataFrame:
    recent = ((doc or {}).get("filings") or {}).get("recent") or {}
    if not recent.get("form"):
        return pd.DataFrame(columns=["date", "accepted", "form", "items"])
    return pd.DataFrame({"date": recent["filingDate"], "accepted": recent["acceptanceDateTime"],
                         "form": recent["form"], "items": recent.get("items") or [""] * len(recent["form"])})


def warnings(doc: dict | None, today: str, flag_days: int) -> list[Warning]:
    """Warnings in a company's SEC filings (data.sec.gov submissions file) from the last `flag_days`."""
    filings = _filings(doc)
    since = (pd.Timestamp(today) - pd.Timedelta(days=flag_days)).strftime("%Y-%m-%d")
    out: list[Warning] = []
    sales = []
    for f in filings[filings["date"] >= since].itertuples():
        later = filings[filings["accepted"] > f.accepted]
        if f.form in LATE_REPORTS:
            what, report, wait = LATE_REPORTS[f.form]
            done = later[later["form"].isin([report, report + "/A"])]
            resolved = f"the late report was filed on {done['date'].min()}" if len(done) else None
            out.append(Warning(f.date, f.form, what, True, resolved, None if resolved else wait))
        elif f.form in ("8-K", "8-K/A"):
            for item in [x.strip() for x in (f.items or "").split(",") if x.strip()]:
                if item in SERIOUS_ITEMS:
                    what, wait = SERIOUS_ITEMS[item]
                    resolved = None
                    if item == "4.02":
                        fixed = later[later["form"].isin(["10-K/A", "10-Q/A"])]
                        resolved = f"amended reports were filed on {fixed['date'].min()}" if len(fixed) else None
                    out.append(Warning(f.date, f"8-K item {item}", what, True, resolved, None if resolved else wait))
                elif item in NOTABLE_ITEMS:
                    out.append(Warning(f.date, f"8-K item {item}", NOTABLE_ITEMS[item], False))
        elif f.form == "144":
            sales.append(f.date)
    if sales:
        out.append(Warning(max(sales), "Form 144", f"{len(sales)} notice(s) that an insider plans to sell shares",
                           False))
    out.sort(key=lambda w: w.date, reverse=True)       # newest first,
    out.sort(key=lambda w: not w.serious)              # serious ones on top (the sort keeps that order)
    return out


def red_flags(doc: dict | None, today: str, flag_days: int) -> list[Warning]:
    """The serious, unresolved warnings: what the daily run alerts on for stocks the paper account holds."""
    return [w for w in warnings(doc, today, flag_days) if w.serious and not w.resolved]


def last_earnings(doc: dict | None) -> str | None:
    """Filing date of the latest earnings release (8-K item 2.02)."""
    filings = _filings(doc)
    hits = filings[filings["form"].eq("8-K") & filings["items"].fillna("").str.contains("2.02", regex=False)]
    return hits["date"].max() if len(hits) else None


# ---------------------------------------------------------------- signals

def model_record(report: str, model: str) -> tuple[float, float, float] | None:
    """(rank IC, its t, top-N after costs t) for one model, read from the model test report's results table."""
    for line in report.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 9 and cells[0] == model and cells[1].isdigit():
            try:
                return float(cells[2]), float(cells[3]), float(cells[7])
            except ValueError:
                return None
    return None


def model_signals(mconn, models: list[str], symbol: str | None, top_n: int, report: str,
                  min_t: float, test_command: str = "model-test", label: str = "{name} ranking model") -> list[Signal]:
    """Where each ranking model puts the stock on its latest scored day. `label` names the signal; the
    ranking models' labels end in "ranking model", which is how `votes` groups them."""
    out = []
    latest_prices = mconn.execute("SELECT MAX(date) FROM prices").fetchone()[0] if mconn else None
    for name in models:
        record = model_record(report, name)
        proven = bool(record and record[1] >= min_t and record[2] >= min_t)
        words = (f"no test report yet (python main.py {test_command})" if record is None else
                 f"{'proven' if proven else 'not proven'}: ranking skill t = {record[1]:+.2f}, top {top_n} "
                 f"after costs t = {record[2]:+.2f} (both need {min_t:g})")
        day = mconn.execute("SELECT MAX(date) FROM model_scores WHERE model = ?", (name,)).fetchone()[0] if mconn else None
        title = label.format(name=name)
        if not day or not symbol:
            out.append(Signal(title, "no score: not in the model's universe" if not symbol else "no scores yet",
                              0, proven, words, False))
            continue
        scores = pd.Series(dict(mconn.execute("SELECT symbol, score FROM model_scores WHERE model = ? AND date = ?",
                                              (name, day))))
        if symbol not in scores:
            out.append(Signal(title, f"no score on {day}", 0, proven, words, False))
            continue
        rank, n = int(scores.rank(ascending=False, method="first")[symbol]), len(scores)
        lean = 1 if rank <= top_n else -1 if rank > n - top_n else 0
        says = f"{LEAN_WORD[lean]}: #{rank} of {n} (the top {top_n} are bought)"
        if latest_prices and day < latest_prices:
            says += f"; scores of {day}, older than the latest prices"
        out.append(Signal(title, says, lean, proven, words))
    return out


def trend_signal(close: pd.Series, params: dict) -> Signal:
    from tradebot.strategies import get_strategy
    fast, slow = int(params.get("fast", 50)), int(params.get("slow", 200))
    name = f"trend rule ({fast}/{slow}-day averages)"
    record = "not proven: no pass-mark test; the league's trend bots were picked with hindsight"
    if len(close.dropna()) < slow:
        return Signal(name, "too little price history", 0, False, record, False)
    target = float(get_strategy("sma_crossover")(close.dropna(), **params).iloc[-1])
    lean = 1 if target >= 0.5 else -1
    says = (f"buy: the {fast}-day average is above the {slow}-day average" if lean > 0
            else f"avoid: the {fast}-day average is below the {slow}-day average")
    return Signal(name, says, lean, False, record)


def research_signal(conn, ticker: str, today: str, max_age_days: int) -> Signal:
    kept = conn.execute("SELECT COUNT(*) FROM research WHERE status = 'ok'").fetchone()[0]
    record = f"not proven: no pass-mark test yet ({kept} notes kept so far)"
    row = conn.execute("SELECT as_of, stance, confidence, summary FROM research WHERE symbol = ? AND status = 'ok' "
                       "ORDER BY id DESC LIMIT 1", (ticker,)).fetchone()
    since = (pd.Timestamp(today) - pd.Timedelta(days=max_age_days)).strftime("%Y-%m-%d")
    if not row or row[0] < since:
        return Signal("Gemini research note (news)", f"no note from the last {max_age_days} days", 0, False, record, False)
    as_of, stance, confidence, summary = row
    lean = {"bullish": 1, "neutral": 0, "bearish": -1}[stance]
    return Signal("Gemini research note (news)", f"{LEAN_WORD[lean]}: {stance}, {confidence:.0%} sure "
                  f"(prices to {as_of}). {summary}", lean, False, record)


def earnings_signal(econn, ticker: str, today: str, max_age_days: int, passed: bool | None, verdict: str) -> Signal:
    name = "Gemini earnings-release note"
    record = (f"{'proven' if passed else 'not proven'}: {verdict}" if passed is not None
              else "not proven: no notes scored yet")
    if econn is None:
        return Signal(name, "no earnings releases read yet", 0, False, record, False)
    row = econn.execute("SELECT f.accepted, n.stance, n.confidence, n.guidance, n.summary FROM notes n "
                        "JOIN filings f USING (accession) WHERE f.ticker = ? AND n.status = 'ok' "
                        "ORDER BY f.accepted DESC LIMIT 1", (ticker,)).fetchone()
    since = (pd.Timestamp(today) - pd.Timedelta(days=max_age_days)).strftime("%Y-%m-%d")
    if not row or row[0][:10] < since:
        return Signal(name, f"no release read in the last {max_age_days} days", 0, bool(passed), record, False)
    accepted, stance, confidence, guidance, summary = row
    lean = {"bullish": 1, "neutral": 0, "bearish": -1}[stance]
    return Signal(name, f"{LEAN_WORD[lean]}: {stance}, {confidence:.0%} sure, guidance {guidance} "
                  f"(filed {accepted[:10]}). {summary}", lean, bool(passed), record)


# ---------------------------------------------------------------- facts

def price_facts(close: pd.Series) -> dict:
    close = close.dropna()
    last = float(close.iloc[-1])
    facts = {"last close": f"${last:,.2f} on {close.index[-1]:%Y-%m-%d}"}
    if len(close) > 21:
        facts["change over the last month"] = f"{last / close.iloc[-22] - 1:+.1%}"
    facts["from its 1-year high"] = f"{last / close.tail(252).max() - 1:+.1%}"
    if len(close) >= 200:
        facts["against its 200-day average"] = f"{last / close.tail(200).mean() - 1:+.1%}"
    returns = close.pct_change().dropna()
    if len(returns) >= 20:
        facts["daily swings (last 20 days, yearly rate)"] = f"{returns.tail(20).std() * np.sqrt(252):.0%}"
    monthly = (close / close.shift(21) - 1).tail(252).dropna()
    if len(monthly):
        facts["worst one-month fall in the past year"] = f"{monthly.min():+.1%}"
    return facts


# ---------------------------------------------------------------- the rules

def decide(signals: list[Signal], warns: list[Warning], company: str) -> tuple[str, str]:
    """Apply the fixed rules (see the module docstring). Returns (verdict, reason)."""
    open_serious = [w for w in warns if w.serious and not w.resolved]
    if open_serious:
        w = open_serious[0]
        return "hold off", (f"{company} filed {w.what} ({w.form}, {w.date}), and it is not resolved. While the "
                            "company's own numbers are in doubt, no signal here can be trusted on it. "
                            f"Wait until {w.wait_for}.")
    proven = [(name, lean) for name, lean, ok in votes(signals) if ok]
    if proven:
        net = sum(lean for _, lean in proven)
        names = ", ".join(name for name, _ in proven)
        if net > 0:
            return "buy", f"The signals that passed their tests ({names}) lean buy."
        if net < 0:
            return "avoid", f"The signals that passed their tests ({names}) lean avoid."
        return "no clear answer", f"The signals that passed their tests ({names}) cancel out."
    return "no clear answer", ("No signal in this project has passed its test, so none can decide. "
                               "Their lean is shown below for information only; it is not a forecast.")


def render(v: Verdict, width: int = 100) -> str:
    import textwrap

    def wrap(text, lead="  ", more="    "):
        return textwrap.fill(text, width, initial_indent=lead, subsequent_indent=more)

    lines = [f"{v.ticker} ({v.company}): verdict on prices up to {v.as_of}", "",
             f"VERDICT: {v.verdict.upper()}", wrap(v.reason, "  ", "  "), ""]
    lines.append("What each part of the project says")
    for s in v.signals:
        lines.append(wrap(f"{s.name}: {s.says}"))
        lines.append(wrap(f"({s.record})", "      ", "      "))
    unproven = [(name, lean) for name, lean, proven in votes(v.signals) if not proven]
    if unproven:
        counts = {w: sum(1 for _, lean in unproven if LEAN_WORD[lean] == w) for w in ("buy", "avoid", "neither")}
        together = " (the ranking models count as one)" if any(n.startswith("ranking models") for n, _ in unproven) else ""
        lines.append(wrap(f"Unproven votes{together}: {counts['buy']} buy, {counts['avoid']} avoid, "
                          f"{counts['neither']} neither. None of them has beaten chance in testing.", "  ", "  "))
    lines += ["", f"Warnings in its SEC filings (last {v.facts.get('flag_days', '?')} days)"]
    if v.facts.get("sec") == "not checked":
        lines.append(wrap(v.facts.get("sec_why", "not checked")))
    elif not v.warnings:
        lines.append("  none found")
    for w in v.warnings:
        status = ("SERIOUS, " + (f"resolved: {w.resolved}" if w.resolved else "not resolved")) if w.serious else "notable"
        lines.append(wrap(f"{w.date}  {w.form}: {w.what} [{status}]"))
    lines += ["", "Price"]
    for name, value in v.facts.get("price", {}).items():
        lines.append(f"  {name}: {value}")
    if v.facts.get("paper"):
        lines += ["", wrap(f"The paper bot: {v.facts['paper']}", "", "  ")]
    if v.size:
        lines += ["", "Sizing, if you buy", wrap(v.size, "  ", "  ")]
    if v.changes:
        lines += ["", "What would change this verdict"] + [wrap(c, "  - ", "    ") for c in v.changes]
    for note in v.notes:
        lines += ["", wrap(f"Note: {note}", "", "  ")]
    tested = ("none of which has yet beaten chance in testing" if not any(p for _, _, p in votes(v.signals))
              else "only some of which have passed their tests")
    lines += ["", wrap(f"Research, not advice: it applies fixed rules to this project's own signals, {tested}.",
                       "", "")]
    return "\n".join(lines)


def save(conn, v: Verdict, text: str) -> int:
    cur = conn.execute(
        "INSERT INTO verdicts (ts, symbol, as_of, verdict, lean, proven_lean, warnings, signals, text) "
        "VALUES (?,?,?,?,?,?,?,?,?)",
        (db.now_utc(), v.ticker, v.as_of, v.verdict, v.lean, v.proven_lean,
         json.dumps([asdict(w) for w in v.warnings]), json.dumps([asdict(s) for s in v.signals]), text))
    conn.commit()
    return cur.lastrowid


# ---------------------------------------------------------------- was it any good?

def scored_from(ts_utc: str, as_of: str) -> str:
    """The date a verdict is scored from: it enters at the first close after this date.

    Written before 4 pm New York, the verdict could still trade at that day's close, so the day before
    counts; written at or after 4 pm (or on a weekend), only a later close can. Never before its prices."""
    written = pd.Timestamp(ts_utc)
    written = (written.tz_localize("UTC") if written.tzinfo is None else written).tz_convert(NEW_YORK)
    day = written.date() if written.hour >= MARKET_CLOSE_HOUR else written.date() - timedelta(days=1)
    return max(day.isoformat(), as_of)


def score(conn, close_for, benchmark: pd.Series, horizons: list[int]) -> pd.DataFrame:
    """Average return after each verdict (and after each unproven lean), minus the benchmark, over each horizon.

    close_for(ticker) -> that stock's closes. One verdict per stock and price date (the first one kept,
    since a later one on the same prices may have seen more news). Entry: see `scored_from`."""
    from tradebot.research import forward_return, forward_window, return_between
    rows = pd.read_sql_query("SELECT id, ts, symbol, as_of, verdict, lean FROM verdicts ORDER BY id", conn)
    rows = rows.drop_duplicates(["symbol", "as_of"], keep="first")
    rows["start"] = [scored_from(r.ts, r.as_of) for r in rows.itertuples()]
    rows["leaning"] = np.sign(rows["lean"]).map({1: "unproven lean: buy", 0: "unproven lean: neither",
                                                 -1: "unproven lean: avoid"})
    closes = {s: close_for(s) for s in rows["symbol"].unique()}
    for h in horizons:
        values = []
        for r in rows.itertuples():
            close = closes[r.symbol]
            window = None if close.empty else forward_window(close, r.start, h)
            market = None if window is None else return_between(benchmark, *window)
            values.append(np.nan if market is None else forward_return(close, r.start, h) - market)
        rows[f"vs_SPY_{h}"] = values
    out = []
    for column in ("verdict", "leaning"):
        for name, group in rows.groupby(column):
            row = {"group": name, "verdicts": len(group)}
            for h in horizons:
                scored = group[f"vs_SPY_{h}"].dropna()
                row[f"scored_{h}"] = len(scored)
                row[f"vs_SPY_{h}"] = scored.mean() if len(scored) else np.nan
            out.append(row)
    return pd.DataFrame(out)


def next_earnings_hint(last: str | None) -> str | None:
    if not last:
        return None
    guess = date.fromisoformat(last) + timedelta(days=91)
    return f"its next earnings release, usually about three months after the last one ({last}): around {guess:%b %d}"
