"""Kronos, a model trained on other markets' candlesticks, as a stock ranker (tradebot/kronos_vendor).

Each trading day, for every stock in the ranking model's universe, Kronos reads the stock's last
`lookback` daily candles (open, high, low, close, volume) and draws `samples` possible paths for the
next `pred_len` days. The stock's score is the paper's own trading signal: the average forecast close
over those days, against today's close. The settings are the paper's for its stock-picking test
(90-day look-back, 10-day forecast, temperature 0.6, top-p 0.9, 10 paths). The forecasts run in
NumPy (tradebot/kronos_numpy.py), checked against the authors' code. Stocks are then ranked by score, like the ranking model's (tradebot/rankmodel.py),
and stored in the same table under the name `kronos.name`.

Point in time:
* A score for day t uses candles up to t's close and nothing later. It is tested from the next open,
  the same way as the ranking model.
* Kronos was trained on data up to June 2024 (Shi et al. 2025, section "Forecasting Task Setup"), and
  its published weights have not changed since 2025-06-30. Scores before `first_day` (2024-07-01)
  would ask it about prices it may have learned, so none are made. The pinned weight versions are in
  config.yaml.
* Kronos is not trained here. Nothing about it is fitted to our stocks, so there are no folds.
* Its sampling is random. Each stock's draws on each day come from a seed made of `seed`, the day and
  the ticker, so a day's scores can be reproduced exactly.
* A score, once stored, is never recomputed.

All settings (config.yaml `kronos`) were fixed on 2026-12-19, before the first score.
"""
from __future__ import annotations

import zlib
from typing import Callable

import numpy as np
import pandas as pd

from tradebot import rankmodel

FIELDS = ["open", "high", "low", "close", "volume"]
TRAINING_DATA_ENDS = "2024-06-30"      # the paper's stated end of Kronos's training data


# ---------------------------------------------------------------- the model

def day_seed(kc: dict, day: pd.Timestamp, symbol: str) -> np.random.Generator:
    """Each stock's random draws on each day come from their own seed, so a score does not depend on
    which other stocks shared its batch or which worker computed it."""
    return np.random.default_rng([int(kc["seed"]), int(day.strftime("%Y%m%d")), zlib.crc32(symbol.encode())])


def forecast_day(engine, day: pd.Timestamp, found: dict[str, pd.DataFrame], kc: dict) -> list[float]:
    """The paper's signal for each stock: the average forecast close over the next `pred_len` days,
    against today's close (Shi et al. 2025, eq. 13: "H-day average expected return")."""
    symbols, frames = list(found), list(found.values())
    out: list[float] = []
    batch, pred_len = int(kc["batch_size"]), int(kc["pred_len"])
    for start in range(0, len(frames), batch):
        part = frames[start:start + batch]
        paths = engine.forecast(part, pred_len, int(kc["samples"]), float(kc["temperature"]), float(kc["top_p"]),
                                [day_seed(kc, day, sym) for sym in symbols[start:start + batch]])
        last = np.array([w["close"].iloc[-1] for w in part])
        out += list(paths[:, :, 3].mean(axis=1) / last - 1)
    return [float(x) for x in out]


_ENGINE = None


def _worker_start(kc: dict) -> None:
    global _ENGINE
    from tradebot.kronos_numpy import Kronos
    _ENGINE = Kronos.load(kc)


def _worker_day(day: pd.Timestamp, found: dict[str, pd.DataFrame], kc: dict) -> tuple[pd.Timestamp, list[str], list[float]]:
    return day, list(found), forecast_day(_ENGINE, day, found, kc)


# ---------------------------------------------------------------- the inputs

def windows_for(panels: dict[str, pd.DataFrame], day: pd.Timestamp, lookback: int) -> dict[str, pd.DataFrame]:
    """symbol -> its last `lookback` candles up to and including `day`, for stocks that traded on `day`
    with that much clean history. Days a stock did not trade are skipped, not filled."""
    close = panels["close"]
    upto = close.index[close.index <= day][-(lookback + 60):]     # a little slack for days a stock skipped
    traded = close.loc[day].dropna().index if day in close.index else []
    out = {}
    for sym in traded:
        frame = pd.DataFrame({f: panels[f].loc[upto, sym] for f in FIELDS}).dropna()
        if len(frame) < lookback or frame.index[-1] != day:
            continue
        frame = frame.tail(lookback)
        if (frame[["open", "high", "low", "close"]] <= 0).any().any():
            continue
        out[sym] = frame
    return out


# ---------------------------------------------------------------- scoring days

def days_to_score(panels: dict[str, pd.DataFrame], stored: set[str], first_day: str) -> list[pd.Timestamp]:
    days = panels["close"].index
    return [d for d in days[days >= pd.Timestamp(first_day)] if d.strftime("%Y-%m-%d") not in stored]


def score_days(conn, panels: dict[str, pd.DataFrame], kc: dict,
               predict: Callable[[pd.Timestamp, dict[str, pd.DataFrame]], list[float]] | None = None,
               say: Callable[[str], None] = print, limit: int | None = None) -> int:
    """Score every day from `first_day` on that has no Kronos scores yet. Saves day by day, so a long
    first run can be stopped and resumed. `predict(day, windows)` replaces the model (tests).
    Returns the number of days scored."""
    import os
    import time
    from concurrent.futures import ProcessPoolExecutor, as_completed

    if pd.Timestamp(kc["first_day"]) <= pd.Timestamp(TRAINING_DATA_ENDS):
        raise ValueError(f"kronos.first_day must be after {TRAINING_DATA_ENDS}, when Kronos's training data ends.")
    todo = days_to_score(panels, rankmodel.stored_days(conn, kc["name"]), kc["first_day"])
    if limit is not None:
        todo = todo[:limit]
    if not todo:
        say("Kronos: every day is scored already.")
        return 0
    say(f"Kronos: {len(todo)} day(s) to score, {todo[0]:%Y-%m-%d} to {todo[-1]:%Y-%m-%d}.")
    started, done = time.monotonic(), 0

    def save(day, symbols, scores):
        nonlocal done
        rows = pd.DataFrame({"date": day.strftime("%Y-%m-%d"), "symbol": symbols, "score": scores})
        rankmodel.save_scores(conn, kc["name"], rows[np.isfinite(rows["score"])])
        done += 1
        if done == 1 or done % 20 == 0 or done == len(todo):
            per_day = (time.monotonic() - started) / done
            say(f"  {day:%Y-%m-%d}: {len(symbols)} stocks scored ({done} of {len(todo)}; {per_day:.0f} s a day, "
                f"about {per_day * (len(todo) - done) / 60:.0f} min left)")

    def inputs(day):
        found = windows_for(panels, day, int(kc["lookback"]))
        if len(found) < rankmodel.MIN_NAMES:
            say(f"  {day:%Y-%m-%d}: only {len(found)} stocks with {kc['lookback']} days of candles; skipped")
            return None
        return found

    if predict is not None:
        for day in todo:
            found = inputs(day)
            if found is not None:
                save(day, list(found), predict(day, found))
        return len(todo)

    workers = max(1, int(kc.get("workers", 1)))
    threads = max(1, (os.cpu_count() or 1) // workers)
    say(f"Loading {kc['weights']} ({kc['weights_revision'][:10]}) in {workers} worker process(es) ...")
    # Each worker's maths library gets its share of the cores; the variables are read when a worker starts.
    saved = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    os.environ.update({k: str(threads) for k in saved})
    try:
        with ProcessPoolExecutor(workers, initializer=_worker_start, initargs=(kc,)) as pool:
            waiting = set()
            for day in todo:
                found = inputs(day)
                if found is not None:
                    waiting.add(pool.submit(_worker_day, day, found, kc))
                if len(waiting) >= 2 * workers:      # keep a few days queued, not all of them in memory
                    finished = next(as_completed(waiting))
                    waiting.remove(finished)
                    save(*finished.result())
            for finished in as_completed(waiting):
                save(*finished.result())
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return len(todo)


# ---------------------------------------------------------------- the test

def evaluate(mconn, data: rankmodel.Dataset, kc: dict, models: list[str], top_n: int,
             cost_bps: float) -> tuple[dict[str, dict], pd.DatetimeIndex]:
    """Kronos and each ranking model, on exactly the days Kronos has scores for."""
    mine = rankmodel.load_scores(mconn, kc["name"])
    days = mine.index[mine.index >= pd.Timestamp(kc["first_day"])]
    results = {kc["name"]: rankmodel.evaluate(mine.loc[days], data, top_n, cost_bps)}
    for name in models:
        theirs = rankmodel.load_scores(mconn, name)
        if not theirs.empty:
            results[name] = rankmodel.evaluate(theirs.loc[theirs.index.isin(days)], data, top_n, cost_bps)
    return results, days


def audit(mconn, kc: dict, panels: dict[str, pd.DataFrame]) -> list[str]:
    """Problems that would break the test's point-in-time rules. Empty means it passed."""
    problems = []
    first = mconn.execute("SELECT MIN(date) FROM model_scores WHERE model = ?", (kc["name"],)).fetchone()[0]
    if first and first <= TRAINING_DATA_ENDS:
        problems.append(f"a score dated {first}, inside Kronos's training data (up to {TRAINING_DATA_ENDS})")
    if first and first < kc["first_day"]:
        problems.append(f"a score dated {first}, before kronos.first_day ({kc['first_day']})")
    rows = pd.read_sql_query("SELECT date, symbol FROM model_scores WHERE model = ?", mconn,
                             params=(kc["name"],), parse_dates=["date"])
    if len(rows):
        close = panels["close"]
        known = rows[rows["symbol"].isin(close.columns) & rows["date"].isin(close.index)]
        traded = [not np.isnan(close.at[d, s]) for d, s in known.itertuples(index=False)]
        missing = len(rows) - int(np.sum(traded))
        if missing:
            problems.append(f"{missing} score(s) for a stock with no candle on the day scored")
    return problems


def passed(results: dict[str, dict], kc: dict) -> tuple[bool, str]:
    """The pass mark fixed before the first score: both t-statistics at `test.min_t` or more."""
    r = results[kc["name"]]
    min_t, min_days = float(kc["test"]["min_t"]), int(kc["test"]["min_days"])
    t_ic, t_net = r["ic"]["t_stat"], r["top_net"]["t_stat"]
    if r["days"] < min_days:
        return False, f"not enough days yet ({r['days']} of {min_days}); no conclusion"
    if np.isfinite(t_ic) and np.isfinite(t_net) and t_ic >= min_t and t_net >= min_t:
        return True, (f"PASS: ranking skill t = {t_ic:+.2f} and top {{n}} after costs t = {t_net:+.2f}, "
                      f"both at least {min_t:g}")
    return False, (f"FAIL: ranking skill t = {t_ic:+.2f}, top {{n}} after costs t = {t_net:+.2f}; "
                   f"both needed {min_t:g}. Kronos stays research")


def render(results: dict[str, dict], days: pd.DatetimeIndex, kc: dict, info: dict, problems: list[str]) -> str:
    _pct, _num = rankmodel._pct, rankmodel._num
    n, h, name = info["top_n"], info["horizon"], kc["name"]
    ok, words = passed(results, kc)
    words = words.replace("{n}", str(n))
    first, last = (f"{days[0]:%Y-%m-%d}", f"{days[-1]:%Y-%m-%d}") if len(days) else ("n/a", "n/a")
    out = [
        "# Kronos test: can a model trained on candlesticks rank next week's winners?", "",
        f"- Model: {kc['weights']} (weights {kc['weights_revision'][:10]}, tokenizer {kc['tokenizer']} "
        f"{kc['tokenizer_revision'][:10]}), not trained or tuned on our stocks",
        f"- Universe: {info['symbols']} stocks, the S&P 500 as it was listed at the end of 2015",
        f"- Each day: the last {kc['lookback']} daily candles in, {kc['samples']} sampled paths of the next "
        f"{kc['pred_len']} days out (temperature {kc['temperature']}, top-p {kc['top_p']}); score = the average "
        "forecast close over those days against today's close. These are the paper's settings for its own "
        "stock-picking test",
        "- Run in NumPy (tradebot/kronos_numpy.py): the same weights and steps as the authors' code, checked "
        "against it to about 1e-5",
        f"- Scored days: {len(days)}, {first} to {last}. Kronos's training data ends {TRAINING_DATA_ENDS}, so no "
        "day it could have learned is used",
        f"- Decision after each day's close; outcome from the next open to the open {h} trading days later "
        "(the same test as the ranking model)",
        "",
        "## Pass mark (fixed 2026-12-19, before the first score)", "",
        f"Kronos passes if, over at least {kc['test']['min_days']} scored days, both its ranking skill and its "
        f"top {n} after costs reach a t-statistic of {float(kc['test']['min_t']):g}.", "",
        f"**Result: {words}.**", "",
        "## Results, on the same days for every model", "",
        f"| Model | Days | Rank IC | t | Days positive | Top {n} vs all, before costs /yr | After costs /yr | t | "
        "Replaced each rebalance |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for model, r in results.items():
        out.append(f"| {model} | {r['days']} | {_num(r['ic']['mean'], 4)} | {_num(r['ic']['t_stat'])} | "
                   f"{r['ic']['share_positive']:.0%} | {_pct(r['top_gross']['per_year'])} | "
                   f"{_pct(r['top_net']['per_year'])} | {_num(r['top_net']['t_stat'])} | {r['turnover']:.0%} |")
    out += [
        "",
        f"Rank IC: the correlation, across stocks, between the score and what happened next (0 = no skill). "
        f"\"Top {n} vs all\": the yearly return of holding the {n} highest-scored stocks, re-picked every {h} days, "
        f"minus holding every stock equally. Costs: {info['cost_bps']:g} bps per trade. The t-statistics count "
        f"each {h}-day window once, so {len(days)} days are about {len(days) // max(h, 1)} separate pieces of "
        "evidence. The ranking models' rows are the same models as in the ranking model test, cut to these days.",
        "",
        "**Stocks sorted into fifths by score** (yearly return minus the average stock)", "",
        "| Model | Lowest fifth | 2nd | 3rd | 4th | Highest fifth |", "|---|---|---|---|---|---|",
    ]
    for model, r in results.items():
        out.append(f"| {model} | " + " | ".join(_pct(q) for q in r["quintiles"]) + " |")
    years = sorted({y for r in results.values() for y in r["ic_by_year"]})
    out += ["", "**Rank IC by year**", "", "| Model | " + " | ".join(map(str, years)) + " |",
            "|---|" + "---|" * len(years)]
    for model, r in results.items():
        out.append(f"| {model} | " + " | ".join(_num(r["ic_by_year"].get(y), 4) for y in years) + " |")
    out += ["", "## Point-in-time audit", ""]
    out += (["Passed: every score is dated after Kronos's training data ends and after kronos.first_day, and "
             "every score is for a stock that traded on its day."] if not problems
            else ["FAILED:"] + [f"- {p}" for p in problems])
    out += ["", "A caveat the audit cannot check: we rely on the paper's statement of where the training data "
                "ends, and on the published weights being the ones the paper describes (they were uploaded on "
                "2025-06-30 and not changed since)."]
    return "\n".join(out)
