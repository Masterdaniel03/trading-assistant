"""Command-line entry point.

    python main.py init                      # create database
    python main.py fetch                     # download/refresh prices for watchlist
    python main.py quote [SYMBOLS...]        # real-time bid/ask from Alpaca (free IEX feed)
    python main.py backtest SPY sma_crossover
    python main.py backtest-all              # every watchlist symbol x every strategy
    python main.py walk-forward [SYMBOLS...] # out-of-sample test, parameters re-picked each fold
    python main.py signals                   # today's signals (what the AI suggests)
    python main.py research [SYMBOLS...]     # LLM reads recent news, writes a stance with reasons
    python main.py research-score            # how past research notes compare with later prices
    python main.py news-archive              # download historical news for the news test
    python main.py news-test                 # does past news predict the next session? (walk-forward)
    python main.py events                    # LLM reads new earnings releases filed with the SEC
    python main.py events-score              # score those notes against later prices
    python main.py verdict NVDA [MORE...]    # buy / avoid / hold off / no clear answer, with every reason
    python main.py verdict-score             # how past verdicts turned out against SPY
    python main.py plan [NVDA ...]           # buy list with prices and dates; keep or sell what you hold
    python main.py plan-score                # how past plans turned out against SPY
    python main.py paper                     # dry run: show orders the bot WOULD place
    python main.py paper --execute           # actually send them to Alpaca paper
    python main.py model-fetch               # prices for the ranking model's wide universe (Alpaca)
    python main.py model-score               # score every stock for the days not scored yet
    python main.py model-test                # walk-forward test of the ranking model, with a report
    python main.py kronos-score              # Kronos (a candlestick model) scores the days not scored yet
    python main.py kronos-test               # Kronos against the ranking models, with its pass mark
    python main.py league                    # replay every league bot and print the leaderboard
    python main.py pause | resume            # stop the paper bot from buying / let it buy again
    python main.py alerts                    # recent alerts; `alert-test` sends a test one
    python main.py dashboard                 # open the web dashboard
    python main.py log-trade buy AAPL 2 228.50 --followed-ai yes --notes "SMA signal"
    python main.py report                    # summary of trades logged
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from tradebot import db, manifest, paper_rank
from tradebot.alerts import raise_alert
from tradebot.backtest import compare, format_metrics, plot_equity, run_backtest, with_stop_loss
from tradebot.config import ROOT, load_config, load_secrets
from tradebot.data import (AlpacaQuotes, drop_incomplete_bars, fetch_many, fetch_prices,
                           fetch_prices_alpaca, history_was_readjusted, incremental_start,
                           periods_per_year)
from tradebot.rebalance import plan_orders
from tradebot.account_sync import sync_account
from tradebot.runlog import RunLog
from tradebot.risk import (RiskViolation, check_daily_loss, check_data_fresh, check_live_allowed,
                           stop_loss_pct, triggered_stops)
from tradebot.strategies import STRATEGIES, get_strategy
from tradebot.walkforward import walk_forward

REPORTS = ROOT / "reports"
LOGS = ROOT / "logs"


def _alert(cfg, conn, level, title, detail="", source=""):
    """Store an alert and send it to every channel that is switched on. Never raises."""
    try:
        raise_alert(conn, level, title, detail, source, cfg=cfg, log_path=LOGS / "alerts.log")
    except Exception as e:  # noqa: BLE001 - an alert must never stop the run that raised it
        print(f"Note: could not record the alert ({type(e).__name__}: {e})")


def _fetch_symbols(cfg):
    """The watchlist plus every symbol a league bot trades, without repeats."""
    from tradebot.league import league_symbols
    return list(dict.fromkeys([*cfg["watchlist"], *cfg["paper_bot"]["symbols"], *league_symbols(cfg)]))


def cmd_init(cfg, args):
    conn = db.connect(cfg["db_path"])
    db.init_db(conn)
    print(f"Database ready at {cfg['db_path']}")


def cmd_fetch(cfg, args):
    conn = db.connect(cfg["db_path"])
    db.init_db(conn)
    symbols = args.symbols or _fetch_symbols(cfg)
    full_start = cfg["start_date"]
    if args.source == "alpaca":
        _fetch_from_alpaca(conn, symbols, full_start)
        return
    starts = ({s: full_start for s in symbols} if args.full else
              {s: incremental_start(db.last_price_date(conn, s), full_start) for s in symbols})
    failed = []
    for sym, result in fetch_many(symbols, start=starts):
        if not isinstance(result, Exception) and starts[sym] != full_start \
                and history_was_readjusted(db.load_close(conn, sym), result):
            print(f"{sym:<8} history re-adjusted (split/dividend); refetching from {full_start}")
            try:
                result = fetch_prices(sym, full_start)
            except Exception as exc:  # noqa: BLE001 - reported below
                result = exc
        if isinstance(result, Exception):
            failed.append(sym)
            print(f"{sym:<8} FAILED  {type(result).__name__}: {result}")
            continue
        blank = result.attrs.get("missing_close", 0)
        final = drop_incomplete_bars(result, sym)
        n = db.upsert_prices(conn, final) if not final.empty else 0
        note = "; today's bar is not final yet, so it was left out" if len(final) < len(result) else ""
        if blank:
            note += f"; Yahoo sent {blank} row(s) with no close, left out. Fetch again later"
        print(f"{sym:<8} {n:>5} rows  (latest: {db.last_price_date(conn, sym)}{note})")
    if failed:
        sys.exit(f"Fetch failed for {', '.join(failed)} (see errors above).")


def _fetch_from_alpaca(conn, symbols, start):
    """Full history from Alpaca, for stocks Yahoo no longer has (e.g. delisted ones)."""
    secrets = load_secrets()
    if not secrets["alpaca_key"] or not secrets["alpaca_secret"]:
        sys.exit("--source alpaca needs ALPACA_API_KEY / ALPACA_SECRET_KEY in .env")
    failed = []
    for sym in symbols:
        try:
            bars = fetch_prices_alpaca(sym, start, secrets["alpaca_key"], secrets["alpaca_secret"])
        except Exception as exc:  # noqa: BLE001 - reported, and the rest carry on
            failed.append(sym)
            print(f"{sym:<8} FAILED  {type(exc).__name__}: {exc}")
            continue
        final = drop_incomplete_bars(bars, sym)
        n = db.upsert_prices(conn, final) if not final.empty else 0
        print(f"{sym:<8} {n:>5} rows  (latest: {db.last_price_date(conn, sym)}, from Alpaca)")
    if failed:
        sys.exit(f"Fetch failed for {', '.join(failed)} (see errors above).")


def cmd_quote(cfg, args):
    secrets = load_secrets()
    try:
        quotes = AlpacaQuotes(secrets["alpaca_key"], secrets["alpaca_secret"]).latest(
            args.symbols or cfg["watchlist"])
    except RuntimeError as e:
        sys.exit(str(e))
    print(f"{'symbol':<8} {'bid':>11} {'ask':>11} {'mid':>11} {'spread':>8}  time (UTC)        source")
    for q in quotes.values():
        spread = f"{q.spread_bps:>6.1f}bp" if q.bid > 0 and q.ask > 0 else f"{'n/a':>8}"
        print(f"{q.symbol:<8} {_price(q.bid)} {_price(q.ask)} {q.mid:>11,.2f} {spread}"
              f"  {q.timestamp:%Y-%m-%d %H:%M:%S}  {q.source}")


def _price(value: float) -> str:
    """A missing bid or ask comes back as 0; show a dash rather than $0.00."""
    return f"{value:>11,.2f}" if value > 0 else f"{'-':>11}"


def _strategy_params(cfg, name, symbol):
    return {**cfg.get("strategies", {}).get(name, {}), "periods_per_year": periods_per_year(symbol)}


def _with_stop(cfg, strategy):
    risk = cfg["risk"]
    return with_stop_loss(strategy, stop_loss_pct(risk), risk["stop_cooldown_bars"])


def _backtest_one(cfg, conn, symbol, strategy_name, plot=True, use_stop=True):
    close = db.load_close(conn, symbol)
    if close.empty:
        raise LookupError(f"No prices for {symbol}. Run: python main.py fetch {symbol}")
    bt = cfg["backtest"]
    ppy = periods_per_year(symbol)
    strat = get_strategy(strategy_name)
    if use_stop and strategy_name != "buy_and_hold":
        strat = _with_stop(cfg, strat)
    res = run_backtest(close, strat(close, **_strategy_params(cfg, strategy_name, symbol)),
                       name=strategy_name, initial_capital=bt["initial_capital"],
                       cost_bps=bt["cost_bps"], periods_per_year=ppy)
    bench = run_backtest(close, STRATEGIES["buy_and_hold"](close), name="buy_and_hold",
                         initial_capital=bt["initial_capital"], cost_bps=bt["cost_bps"],
                         periods_per_year=ppy)
    if plot:
        REPORTS.mkdir(exist_ok=True)
        path = plot_equity([res, bench], str(REPORTS / f"{symbol}_{strategy_name}.png"),
                           title=f"{symbol}: {strategy_name} vs buy & hold")
        print(f"Chart saved: {path}")
    return res, bench


def cmd_backtest(cfg, args):
    conn = db.connect(cfg["db_path"])
    try:
        res, bench = _backtest_one(cfg, conn, args.symbol, args.strategy, use_stop=not args.no_stop)
    except LookupError as e:
        sys.exit(str(e))
    print("Stop-loss: off" if args.no_stop else f"Stop-loss: {stop_loss_pct(cfg['risk']):.1%}")
    print(f"\n{args.symbol}  {res.equity.index[0].date()} -> {res.equity.index[-1].date()}")
    print(format_metrics(compare([res, bench])).to_string())


def cmd_backtest_all(cfg, args):
    conn = db.connect(cfg["db_path"])
    rows, skipped = [], []
    for sym in cfg["watchlist"]:
        if db.last_price_date(conn, sym) is None:
            skipped.append(sym)
            continue
        for name in STRATEGIES:
            if name == "buy_and_hold":
                continue
            res, bench = _backtest_one(cfg, conn, sym, name, plot=False)
            rows.append({"symbol": sym, "strategy": name,
                         **{f"strat_{k}": v for k, v in res.metrics.items() if k in ("cagr", "sharpe", "max_drawdown")},
                         **{f"bh_{k}": v for k, v in bench.metrics.items() if k in ("cagr", "sharpe", "max_drawdown")}})
    if skipped:
        print(f"Skipped (no prices, run `python main.py fetch`): {', '.join(skipped)}\n")
    if not rows:
        sys.exit("Nothing to backtest.")
    df = pd.DataFrame(rows)
    df["beats_bh_sharpe"] = df["strat_sharpe"] > df["bh_sharpe"]
    REPORTS.mkdir(exist_ok=True)
    df.to_csv(REPORTS / "backtest_summary.csv", index=False)
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 140):
        print(df.to_string(index=False))
    print(f"\nSaved {REPORTS / 'backtest_summary.csv'}")


def cmd_walk_forward(cfg, args):
    conn = db.connect(cfg["db_path"])
    wf, bt = cfg["walk_forward"], cfg["backtest"]
    names = [args.strategy] if args.strategy else list(wf["grids"])
    symbols = args.symbols or cfg["watchlist"]
    record = manifest.build("walk-forward", symbols,
                            options={"symbols": args.symbols, "strategy": args.strategy, "no_stop": args.no_stop})
    rows, skipped = [], []
    for sym in symbols:
        close = db.load_close(conn, sym)
        ppy = periods_per_year(sym)
        for name in names:
            try:
                strat = get_strategy(name) if args.no_stop else _with_stop(cfg, get_strategy(name))
                r = walk_forward(close, strat, wf["grids"][name],
                                 train_bars=wf["train_years"] * ppy, test_bars=wf["test_years"] * ppy,
                                 name=name, initial_capital=bt["initial_capital"],
                                 cost_bps=bt["cost_bps"], periods_per_year=ppy)
            except ValueError as e:
                skipped.append(f"{sym}/{name}: {e}")
                continue
            rows.append({"symbol": sym, "strategy": name, "folds": len(r.folds),
                         "train_sharpe": r.mean_train_sharpe,
                         "oos_sharpe": r.oos.metrics["sharpe"], "bh_sharpe": r.benchmark.metrics["sharpe"],
                         "oos_cagr": r.oos.metrics["cagr"], "bh_cagr": r.benchmark.metrics["cagr"],
                         "oos_max_dd": r.oos.metrics["max_drawdown"],
                         "bh_max_dd": r.benchmark.metrics["max_drawdown"],
                         "folds_beat_bh": r.folds_beating_benchmark})
            if args.verbose:
                print(f"\n{sym} {name}")
                print(pd.DataFrame(r.folds).to_string(index=False))
    for s in skipped:
        print(f"Skipped {s}")
    if not rows:
        sys.exit("Nothing to test. Run: python main.py fetch")
    df = pd.DataFrame(rows)
    df["beats_bh_sharpe"] = df["oos_sharpe"] > df["bh_sharpe"]
    REPORTS.mkdir(exist_ok=True)
    path = REPORTS / "walk_forward_summary.csv"
    df.to_csv(path, index=False)
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 180):
        print(df.to_string(index=False))
    print(f"\nSaved {path}, and its run record in {manifest.write(record, path).name}")


def _current_targets(cfg, conn, strategy_name, symbols, log=True):
    strat = get_strategy(strategy_name)
    targets = {}
    for sym in symbols:
        close = db.load_close(conn, sym)
        if close.empty:
            continue
        t = float(strat(close, **_strategy_params(cfg, strategy_name, sym)).iloc[-1])
        targets[sym] = t
        if log:
            db.log_signal(conn, sym, strategy_name, t,
                          reason=f"as of {close.index[-1].date()} close={close.iloc[-1]:.2f}")
    return targets


def cmd_signals(cfg, args):
    conn = db.connect(cfg["db_path"])
    db.init_db(conn)
    name = args.strategy or cfg["paper_bot"]["strategy"]
    targets = _current_targets(cfg, conn, name, cfg["watchlist"])
    print(f"Signals ({name})  1 = full position, 0 = stay out")
    for sym, t in targets.items():
        print(f"  {sym:<8} {t:.2f}")


def cmd_research(cfg, args):
    """Advisory only: notes are logged and scored, and the bot does not trade on them."""
    from tradebot import research
    from tradebot.llm import DEFAULT_MODELS, GeminiLLM
    from tradebot.news import AlpacaNews, select_items

    rc = cfg.get("research", {})
    secrets = load_secrets()
    conn = db.connect(cfg["db_path"])
    db.init_db(conn)
    symbols = args.symbols or cfg["watchlist"]
    since = datetime.now(timezone.utc) - timedelta(days=rc.get("news_lookback_days", 3))
    try:
        news = AlpacaNews(secrets["alpaca_key"], secrets["alpaca_secret"])
        models = rc.get("models") or ([rc["model"]] if rc.get("model") else DEFAULT_MODELS)
        llm = None if args.show_prompt else GeminiLLM(
            secrets["gemini_key"], models, rc.get("requests_per_minute", 5))
    except RuntimeError as e:
        sys.exit(str(e))

    def recent_news(sym):
        return select_items(news.recent(sym, since), rc.get("max_news_items", 12))

    if args.show_prompt:   # show exactly what the model would be sent, and call nothing
        for sym in symbols:
            close = db.load_close(conn, sym)
            prompt = None if close.empty else research.prompt_for(
                sym, close, recent_news(sym), periods_per_year(sym))
            print(prompt or f"{sym}: no prices or no recent news, so nothing would be sent.")
            print("-" * 72)
        return

    with RunLog(LOGS / "research.log", f"research ({', '.join(llm.models)})") as say:
        for sym in symbols:
            close = db.load_close(conn, sym)
            if close.empty:
                say(f"{sym}  no prices stored. Run: python main.py fetch {sym}")
                continue
            try:
                items = recent_news(sym)
            except Exception as e:  # noqa: BLE001 - one symbol's news must not stop the rest
                say(f"{sym}  could not get news: {type(e).__name__}: {e}")
                continue
            db.save_news(conn, items)
            note = research.research_symbol(conn, sym, close, items, llm,
                                            periods_per_year(sym), refresh=args.refresh)
            say(research.render(note))
            say()
            if note.stop_batch:
                say("No Gemini model could answer, so the remaining symbols were skipped to save "
                    "quota. Run it again later; answers already kept are reused, not re-asked.")
                break
        say("Advisory only: these notes are logged and scored. The bot does not trade on them.")


def cmd_research_score(cfg, args):
    from tradebot import research

    conn = db.connect(cfg["db_path"])
    db.init_db(conn)
    bench = cfg["benchmark"]
    table = research.score(conn, benchmark=bench)
    if table["notes"].sum() == 0:
        print("No research notes kept yet. Run: python main.py research")
        return
    print("Average return after each kind of note. A note is scored from the first close")
    print("after it was written, over the next 1, 5 and 20 bars.")
    print(f"vs_{bench}_N is that return minus {bench}'s over the same days (notes on {bench}")
    print("itself are left out of it). These stocks move with the market, so in a falling")
    print(f"week every bearish note looks right: judge the notes by vs_{bench}, not avg_return.\n")
    with pd.option_context("display.float_format", "{:+.2%}".format, "display.width", 160):
        print(table.to_string(index=False))
    if table[[c for c in table if c.startswith("scored_")]].to_numpy().sum() == 0:
        print("\nNone are old enough to score yet. Check back after a few trading days.")
    else:
        print("\nNotes on the same symbol a few days apart cover mostly the same days, so they")
        print("are not separate pieces of evidence. A few weeks of notes prove little either way.")


def _event_setup(cfg):
    """events.db, the companies to watch (CIK -> 2015 ticker, today's ticker), and the SEC client."""
    from tradebot import events, fundamentals

    ec, fc = cfg.get("events"), cfg.get("fundamentals")
    if not ec or not fc:
        sys.exit("config.yaml needs both an `events` and a `fundamentals` section.")
    conn = events.connect(str(ROOT / ec["path"]))
    links = fundamentals.read_links(fc["ciks"], fc.get("successors"))
    tickers = paper_rank.read_ticker_map(ROOT / cfg["paper_bot"].get("tickers", "universes/sp500_2016_tickers_today.csv"))
    if not tickers:
        sys.exit("No list of today's tickers. Run: python scripts/build_tickers_today.py")
    today = datetime.now(ZoneInfo("America/New_York")).date().isoformat()
    return ec, conn, events.companies(links, tickers, today)


def _red_flag_check(cfg, bconn, held, say):
    """While `events` reads each company's filing list: alert once per serious, unresolved SEC warning
    (a late-report notice, a non-reliance 8-K, ...) on a stock the paper account holds. See verdict.py."""
    from tradebot import verdict

    flag_days = int((cfg.get("verdict") or {}).get("flag_days", 90))
    today = datetime.now(ZoneInfo("America/New_York")).date().isoformat()

    def check(ticker, doc):
        if ticker not in held:
            return
        for w in verdict.red_flags(doc, today, flag_days):
            title = f"SEC warning on {ticker}: {w.form} filed {w.date}"
            if bconn.execute("SELECT 1 FROM alerts WHERE title = ?", (title,)).fetchone():
                continue                                  # already told
            say(f"  {title}: {w.what}")
            _alert(cfg, bconn, "warning", title,
                   f"{(doc or {}).get('name') or ticker} (held by the paper account) filed {w.what}. "
                   f"Not resolved until {w.wait_for}. The paper bot does not act on this; "
                   f"see python main.py verdict {ticker}", "events")
    return check


def cmd_events(cfg, args):
    """Find new earnings releases (SEC 8-K item 2.02) and let the LLM read them. Trades nothing."""
    from tradebot import events, fundamentals
    from tradebot.llm import DEFAULT_MODELS, GeminiLLM

    ec, conn, firms = _event_setup(cfg)
    secrets = load_secrets()
    agent = secrets["sec_user_agent"]
    sec = fundamentals.Sec(agent)
    bconn = db.connect(cfg["db_path"])
    db.init_db(bconn)
    held = events.held_tickers(bconn)
    with RunLog(LOGS / "events.log", "events") as say:
        say(f"Earnings releases (8-K item {', '.join(ec['items'])}) accepted from {ec['start']} on, "
            f"for {len(firms)} companies.")
        events.find_new(conn, sec, firms, ec["start"], ec["items"], say,
                        on_doc=_red_flag_check(cfg, bconn, held, say))
        if args.find_only:
            return
        if not agent or "@" not in agent:
            say("Cannot read the releases: SEC serves filing documents only to programs that give a name "
                "and e-mail address. Set SEC_USER_AGENT in .env, e.g. SEC_USER_AGENT=Jane Doe jane@example.com")
            sys.exit(1)
        rc = cfg.get("research", {})
        try:
            llm = GeminiLLM(secrets["gemini_key"], rc.get("models") or DEFAULT_MODELS,
                            rc.get("requests_per_minute", 5))
        except RuntimeError as e:
            sys.exit(str(e))
        def tell(note):
            # Only stocks the paper account holds: an alert for every release would be noise.
            if note["ticker"] in held:
                _alert(cfg, bconn, "info", f"Earnings release: {note['ticker']} read as {note['stance']}",
                       f"{note['company'] or note['ticker']} (held by the paper account). Guidance: "
                       f"{note['guidance']}. {note['summary']} Advisory only: the bot does not trade on it.",
                       "events")

        result = events.read_waiting(conn, sec, llm, int(ec["reads_per_day"]), float(ec["max_age_days"]),
                                     int(ec["max_chars"]), say, on_note=tell)
        say(f"Read {result.read}: {result.kept} kept, {result.rejected} rejected, {result.failed} failed. "
            f"{result.skipped} skipped (too old to read, or no release text).")
        if result.stopped:
            say(f"Stopped early: {result.stopped}")
        say("Advisory only: these notes are scored by `events-score`. Nothing trades on them.")
        if result.stopped and result.kept == 0:
            sys.exit(1)


def cmd_events_score(cfg, args):
    """Score the LLM's notes on earnings releases against later prices (reports/events_report.md)."""
    from tradebot import events

    ec, conn, firms = _event_setup(cfg)
    record = manifest.build("events-score", [sym for sym, _ in firms.values()])
    mconn = db.connect(cfg["model"]["prices_path"])
    bconn = db.connect(cfg["db_path"])
    horizons = [int(h) for h in ec["horizons"]]
    notes = events.scored_notes(conn, mconn, bconn, horizons, cfg["benchmark"])
    statuses = dict(conn.execute("SELECT status, COUNT(*) FROM notes GROUP BY status ORDER BY status"))
    found = {"items": ec["items"], "start": ec["start"], "companies": len(firms),
             "filings": conn.execute("SELECT COUNT(*) FROM filings").fetchone()[0], "statuses": statuses}
    check = events.audit(conn, notes, ec["start"])
    report = events.render(found, notes, ec["test"], horizons, check)
    _save_report(REPORTS / "events_report.md", report, record)
    if not check["passed"]:
        sys.exit("The point-in-time audit failed: see the report.")


def _refresh_prices(cfg, conn, sym) -> str | None:
    """Bring one stock's closes in the main database up to date. Returns the problem in words, or None."""
    full_start = cfg["start_date"]
    start = incremental_start(db.last_price_date(conn, sym), full_start)
    try:
        result = fetch_prices(sym, start)
        if start != full_start and history_was_readjusted(db.load_close(conn, sym), result):
            result = fetch_prices(sym, full_start)
    except Exception as e:  # noqa: BLE001 - the verdict goes on with the prices stored
        return f"could not fetch new prices ({type(e).__name__}: {e})"
    final = drop_incomplete_bars(result, sym)
    if not final.empty:
        db.upsert_prices(conn, final)
    return None


def _sec_cik(sec, agent, ticker) -> tuple[int | None, str]:
    """A company's SEC number from SEC's ticker list (www.sec.gov, which wants a name and e-mail)."""
    if not agent or "@" not in agent:
        return None, ("its SEC number is not on file here, and looking it up needs SEC_USER_AGENT in .env "
                      "(your name and e-mail, which SEC asks for)")
    try:
        reply = sec.get("https://www.sec.gov/files/company_tickers.json")
    except Exception as e:  # noqa: BLE001 - reported in the verdict
        return None, f"SEC's ticker list could not be read ({type(e).__name__})"
    wanted = ticker.replace(".", "-").upper()
    for row in ((reply.json() if reply is not None else {}) or {}).values():
        if str(row.get("ticker", "")).upper() == wanted:
            return int(row["cik_str"]), ""
    return None, "SEC's ticker list has no company under this ticker"


def _sec_filings(sec, agent, links, sym2015, ticker, today) -> tuple[dict | None, str]:
    """A company's SEC filings list (or None, and why not). The model's CIK list first, else SEC's ticker list."""
    from tradebot import events

    cik, why = None, ""
    if sym2015:
        cik = next(iter(events.companies(links, {sym2015: ticker}, today)), None)
    if cik is None:
        cik, why = _sec_cik(sec, agent, ticker)
    if cik is None:
        return None, why
    try:
        reply = sec.get(events.SUBMISSIONS_URL.format(cik=cik))
        doc = None if reply is None else reply.json()
        return doc, "" if doc else "SEC has no filings list for it"
    except Exception as e:  # noqa: BLE001 - reported by the caller
        return None, f"SEC could not be reached ({type(e).__name__})"


def _paper_status(conn, bot, ticker, close) -> str:
    """Whether the paper account holds the stock, and whether a stop-loss cooldown bars it."""
    parts = []
    row = conn.execute("SELECT market_value, unrealized_plpc, ts FROM positions WHERE account = 'alpaca_paper' "
                       "AND symbol = ?", (ticker,)).fetchone()
    if row:
        parts.append(f"holds ${row[0]:,.0f} of it ({row[1]:+.1%} since it bought; as of {row[2][:10]})")
    else:
        parts.append("does not hold it")
    stopped = db.last_stop_date(conn, ticker)
    if stopped and bot is not None:
        cooldown = int(bot.risk["stop_cooldown_bars"])
        left = cooldown - int((close.index > pd.Timestamp(stopped)).sum())
        if left > 0:
            parts.append(f"its stop-loss sold it on {stopped}, so it may not buy it back for {left} more "
                         f"trading day(s)")
        else:
            parts.append(f"its stop-loss last sold it on {stopped}")
    if bot is not None:
        parts.append(f"it follows {bot.name}, which buys the {bot.top_n} stocks the {bot.model} model ranks "
                     f"highest")
    return "; ".join(parts) + "."


def cmd_verdict(cfg, args):
    """One verdict per stock: every signal, how much each has proven, SEC warnings, fixed rules.

    Research, not advice: nothing trades on it. See tradebot/verdict.py for the rules."""
    from tradebot import events, fundamentals, verdict
    from tradebot.llm import DEFAULT_MODELS, GeminiLLM
    from tradebot.news import AlpacaNews, select_items
    from tradebot import research

    vc = cfg.get("verdict")
    if not vc:
        sys.exit("config.yaml needs a `verdict` section.")
    secrets = load_secrets()
    agent = secrets["sec_user_agent"]
    sec = fundamentals.Sec(agent)
    conn = db.connect(cfg["db_path"])
    db.init_db(conn)
    mc = cfg["model"]
    mconn = db.connect(mc["prices_path"]) if Path(mc["prices_path"]).exists() else None
    tickers = paper_rank.read_ticker_map(ROOT / cfg["paper_bot"].get("tickers", "universes/sp500_2016_tickers_today.csv"))
    to_2015 = {today: sym for sym, today in tickers.items()}
    fc = cfg.get("fundamentals") or {}
    links = fundamentals.read_links(fc["ciks"], fc.get("successors")) if fc.get("ciks") else {}
    report_path = REPORTS / "model_test_report.md"
    report = report_path.read_text(encoding="utf-8") if report_path.exists() else ""
    try:
        bot = paper_rank.followed_bot(cfg, cfg["paper_bot"]["follow"]) if cfg["paper_bot"].get("follow") else None
    except ValueError:
        bot = None
    today = datetime.now(ZoneInfo("America/New_York")).date().isoformat()

    # The earnings-release notes' pass mark, from the notes scored so far.
    ec = cfg.get("events") or {}
    econn, passed, pass_words = None, None, ""
    if ec.get("path") and (ROOT / ec["path"]).exists():
        econn = events.connect(str(ROOT / ec["path"]))
        try:
            notes = events.scored_notes(econn, mconn, conn, [int(h) for h in ec["horizons"]], cfg["benchmark"])
            mark = events.pass_mark(notes, ec["test"])
            passed, pass_words = mark["passed"], mark["verdict"]
        except Exception as e:  # noqa: BLE001 - shown as "not proven"
            pass_words = f"its test could not be read ({type(e).__name__})"

    llm = None
    with RunLog(LOGS / "verdict.log", f"verdict {' '.join(args.symbols)}") as say:
        for asked in args.symbols:
            ticker = asked.upper()
            notes_out = []
            if ticker not in to_2015 and ticker in tickers and tickers[ticker] != ticker:
                notes_out.append(f"{ticker} now trades as {tickers[ticker]}, so this is about {tickers[ticker]}.")
                ticker = tickers[ticker]
            sym2015 = to_2015.get(ticker)

            # Prices: the main database, brought up to date, else the model's own.
            if not args.offline:
                problem = _refresh_prices(cfg, conn, ticker)
                if problem:
                    notes_out.append(f"{problem}; the stored prices were used.")
            close = db.load_close(conn, ticker)
            if close.empty and mconn is not None and sym2015:
                close = db.load_close(mconn, sym2015)
            if close.empty:
                say(f"{ticker}: no prices. Check the ticker, or run: python main.py fetch {ticker}")
                say()
                continue
            as_of = close.index[-1].strftime("%Y-%m-%d")
            spy_last = db.last_price_date(conn, cfg["benchmark"])
            if spy_last and as_of < spy_last:
                notes_out.append(f"its prices end on {as_of}, before {cfg['benchmark']}'s ({spy_last}).")

            # The company's SEC filings.
            facts = {"flag_days": vc["flag_days"], "price": verdict.price_facts(close)}
            doc, why = _sec_filings(sec, agent, links, sym2015, ticker, today)
            if not doc:
                facts.update(sec="not checked", sec_why=f"Not checked: {why}.")
            warns = verdict.warnings(doc, today, int(vc["flag_days"])) if doc else []
            company = (doc or {}).get("name") or ticker

            # A fresh research note, if the last one is too old (one Gemini call).
            if not args.no_llm:
                latest = conn.execute("SELECT MAX(as_of) FROM research WHERE symbol = ? AND status = 'ok'",
                                      (ticker,)).fetchone()[0]
                since = (pd.Timestamp(today) - pd.Timedelta(days=int(vc["research_max_age_days"]))).strftime("%Y-%m-%d")
                if not latest or latest < since:
                    rc = cfg.get("research", {})
                    try:
                        llm = llm or GeminiLLM(secrets["gemini_key"], rc.get("models") or DEFAULT_MODELS,
                                               rc.get("requests_per_minute", 5))
                        news = AlpacaNews(secrets["alpaca_key"], secrets["alpaca_secret"])
                        items = select_items(news.recent(ticker, datetime.now(timezone.utc)
                                                         - timedelta(days=rc.get("news_lookback_days", 3))),
                                             rc.get("max_news_items", 12))
                        db.save_news(conn, items)
                        note = research.research_symbol(conn, ticker, close, items, llm, periods_per_year(ticker))
                        if note.status != "ok":
                            notes_out.append(f"a new research note was asked for but not kept ({note.status}"
                                             + (f": {note.detail}" if note.detail else "") + ").")
                    except Exception as e:  # noqa: BLE001 - the verdict goes on without a new note
                        notes_out.append(f"no new research note ({type(e).__name__}: {e}).")

            signals = verdict.model_signals(mconn, list(mc["models"]), sym2015, int(mc["top_n"]), report,
                                            float(vc["min_t"]))
            kc = cfg.get("kronos")
            if kc:   # its own vote: a different idea from the ranking models, with its own test
                kreport = REPORTS / "kronos_test_report.md"
                signals += verdict.model_signals(
                    mconn, [kc["name"]], sym2015, int(mc["top_n"]),
                    kreport.read_text(encoding="utf-8") if kreport.exists() else "", float(vc["min_t"]),
                    "kronos-test", "Kronos candlestick model")
            signals.append(verdict.trend_signal(close, _strategy_params(cfg, "sma_crossover", ticker)))
            signals.append(verdict.research_signal(conn, ticker, today, int(vc["research_max_age_days"])))
            signals.append(verdict.earnings_signal(econn, ticker, today, int(vc["earnings_note_max_age_days"]),
                                                   passed, pass_words))
            choice, reason = verdict.decide(signals, warns, company)

            facts["paper"] = _paper_status(conn, bot, ticker, close)
            size = ""
            if bot is not None:
                cap, stop = float(bot.risk["max_position_pct"]), stop_loss_pct(bot.risk)
                size = (f"The paper bot puts at most {cap:.0%} of the account in one stock and sells at "
                        f"-{stop:.1%}, so a full stop-loss costs about {cap * stop:.1%} of the account.")
                worst = facts["price"].get("worst one-month fall in the past year")
                if worst:
                    fall = -float(worst.strip("%")) / 100
                    size += (f" This stock's worst one-month fall in the past year was {worst}: at a {cap:.0%} "
                             f"position, a fall like that costs {cap * fall:.1%} of the account.")
            changes = [f"{w.wait_for} ({w.form} filed {w.date})" for w in warns if w.serious and not w.resolved]
            hint = verdict.next_earnings_hint(verdict.last_earnings(doc)) if doc else None
            if hint:
                changes.append(hint + "; the `events` step reads it when it is filed")
            changes.append("a signal passing its pre-registered test (`model-test`, `events-score`): only "
                           "then may it decide")
            v = verdict.Verdict(ticker, company, as_of, choice, reason, signals, warns, facts, notes_out,
                                changes, size)
            text = verdict.render(v)
            verdict.save(conn, v, text)
            say(text)
            say()


def cmd_verdict_score(cfg, args):
    """How the stored verdicts turned out: the return after each kind, minus SPY's."""
    from tradebot import verdict

    conn = db.connect(cfg["db_path"])
    db.init_db(conn)
    if not conn.execute("SELECT COUNT(*) FROM verdicts").fetchone()[0]:
        print("No verdicts stored yet. Run: python main.py verdict TICKER")
        return
    bench = cfg["benchmark"]
    horizons = [int(h) for h in cfg["verdict"]["horizons"]]
    table = verdict.score(conn, lambda s: db.load_close(conn, s), db.load_close(conn, bench), horizons)
    print(f"Return after each verdict, minus {bench}'s over the same days, {' and '.join(map(str, horizons))} "
          "trading days on.")
    print("Each verdict enters at the first close it could have traded at. One verdict per stock and price date.\n")
    with pd.option_context("display.float_format", "{:+.2%}".format, "display.width", 160):
        print(table.to_string(index=False))
    print("\nVerdicts on the same stock a few days apart cover mostly the same days, so they are not separate")
    print("evidence. The lean rows show whether the unproven signals, taken together, point the right way.")


def cmd_plan(cfg, args):
    """A trade plan: a buy list with prices and dates, and keep or sell for your holdings (tradebot/plan.py).

    Research, not advice: nothing here sends an order. Every plan is stored and scored later (`plan-score`)."""
    from tradebot import fundamentals, modeldata, rankmodel, verdict
    from tradebot import plan as tp
    from tradebot.data import last_completed_session

    pc = cfg.get("plan")
    if not pc:
        sys.exit("config.yaml needs a `plan` section.")
    mc = cfg["model"]
    if not Path(mc["prices_path"]).exists():
        sys.exit("No model prices yet. Run: python main.py model-fetch, then python main.py model-score")
    follow = cfg["paper_bot"].get("follow")
    if not follow:
        sys.exit("The plan copies the league bot the paper account follows (paper_bot.follow), and none is set.")
    bot = paper_rank.followed_bot(cfg, follow)
    conn = db.connect(cfg["db_path"])
    db.init_db(conn)
    mconn = db.connect(mc["prices_path"])
    day = mconn.execute("SELECT MAX(date) FROM model_scores WHERE model = ?", (bot.model,)).fetchone()[0]
    if not day:
        sys.exit(f"No {bot.model} scores yet. Run: python main.py model-score")
    account_value = args.account if args.account else pc.get("account_value")
    settings = tp.Settings(bot.model, bot.name, bot.top_n, bot.rebalance_days, stop_loss_pct(bot.risk),
                           float(bot.risk["max_position_pct"]) if pc.get("position_cap", True) else None,
                           float(pc["entry_limit_sigmas"]), float(account_value) if account_value else None,
                           float(pc.get("min_price") or 0.0),
                           float(pc["max_fall_3y"]) if pc.get("max_fall_3y") else None)
    vol_days = int(pc["vol_days"])
    now = tp.now_new_york()
    today = now.date().isoformat()
    tickers = paper_rank.read_ticker_map(ROOT / cfg["paper_bot"].get("tickers", "universes/sp500_2016_tickers_today.csv"))
    to_2015 = {now_t: sym for sym, now_t in tickers.items()}
    report_path = REPORTS / "model_test_report.md"
    record = tp.model_row(report_path.read_text(encoding="utf-8"), bot.model) if report_path.exists() else None

    with RunLog(LOGS / "plan.log", ("plan " + " ".join(args.symbols)).strip()) as say:
        # Past picks -> estimates; today's scores -> ranks.
        panels, _ = modeldata.load_clean_panels(mconn, mc.get("break_ratio"))
        opens, closes = panels["open"], panels["close"]
        scores = rankmodel.load_scores(mconn, bot.model)
        cal = tp.calibrate(scores, opens, closes, settings.horizon, settings.top_n, vol_days,
                           (float(pc["range"][0]), float(pc["range"][1])))
        _, sigma = tp.moves(opens, closes, settings.horizon, vol_days)
        high_3y = closes.loc[:pd.Timestamp(day)].tail(tp.THREE_YEARS).max()
        latest = scores.loc[pd.Timestamp(day)].dropna().sort_values(ascending=False, kind="stable")
        ranks = latest.rank(ascending=False, method="first").astype(int)
        n = len(latest)

        def model_facts(sym):
            if sym is None or sym not in closes.columns:
                return None, None, None, None, None
            last, vol = closes.at[pd.Timestamp(day), sym], sigma.at[pd.Timestamp(day), sym]
            rank = int(ranks[sym]) if sym in ranks.index else None
            return rank, (n if rank else None), (float(last) if pd.notna(last) else None), \
                (float(vol) if pd.notna(vol) else None), float(high_3y[sym])

        def main_db_facts(ticker):
            """A stock the model doesn't price: its closes from the main database."""
            if not args.offline:
                problem = _refresh_prices(cfg, conn, ticker)
                if problem:
                    return None, None, None, problem
            close = db.load_close(conn, ticker).dropna()
            if close.empty:
                return None, None, None, f"no prices for {ticker} (check the ticker, or run: python main.py fetch {ticker})"
            vol = close.pct_change().tail(vol_days).std() if len(close) > vol_days else float("nan")
            note = "" if close.index[-1].strftime("%Y-%m-%d") == day else \
                f"its price is from {close.index[-1]:%Y-%m-%d}, the model's from {day}."
            return float(close.iloc[-1]), (float(vol) if pd.notna(vol) else None), \
                float(close.tail(tp.THREE_YEARS).max()), note

        # The trading days ahead: Alpaca's exchange calendar, else weekdays.
        sessions, calendar_note = [], ""
        if not args.offline:
            try:
                from tradebot.broker import AlpacaBroker
                secrets = load_secrets()
                sessions = AlpacaBroker(secrets["alpaca_key"], secrets["alpaca_secret"],
                                        paper=secrets["alpaca_paper"]).trading_days(back=20, ahead=40)
            except Exception as e:  # noqa: BLE001 - weekdays instead, and the plan says so
                calendar_note = f"The exchange calendar could not be read ({type(e).__name__}). "
        if not sessions:
            sessions = sorted({*[d.strftime("%Y-%m-%d") for d in closes.index[-5:]], *tp.weekdays(day, 30)})
            calendar_note += "The dates below count weekdays: a market holiday moves each one a day later."
        entry = tp.entry_session(sessions, day, now)
        plan = tp.Plan(day, now.strftime("%Y-%m-%d %H:%M New York time"), settings, cal, record,
                       float(cfg["verdict"]["min_t"]), entry, tp.session_after(sessions, entry, settings.horizon - 1),
                       tp.session_after(sessions, entry, settings.horizon), calendar_note.strip())
        finished = last_completed_session([s for s in sessions if s <= today])
        if finished and finished > day:
            plan.notes.append(f"The model's scores are from {day}, but {finished} has finished since. Run "
                              "`python main.py model-fetch` and `python main.py model-score` first.")

        # SEC: the verdict's rule 1, for stocks the plan would buy.
        sec_on = bool(pc.get("sec_check")) and not args.offline
        if sec_on:
            secrets = load_secrets()
            agent = secrets["sec_user_agent"]
            sec = fundamentals.Sec(agent)
            fc = cfg.get("fundamentals") or {}
            links = fundamentals.read_links(fc["ciks"], fc.get("successors")) if fc.get("ciks") else {}
        unchecked = []

        def sec_bar(sym2015, ticker) -> str:
            if not sec_on:
                return ""
            doc, why = _sec_filings(sec, agent, links, sym2015, ticker, today)
            if not doc:
                unchecked.append(f"{ticker} ({why})")
                return ""
            serious = [w for w in verdict.warnings(doc, today, int(cfg["verdict"]["flag_days"]))
                       if w.serious and not w.resolved]
            if not serious:
                return ""
            w = serious[0]
            return f"its SEC filings show {w.what} ({w.form}, {w.date}), not resolved; wait until {w.wait_for}"

        def plan_for(ticker, sym2015, holding=None, replaces=False):
            rank, count, last, vol, high = model_facts(sym2015)
            note = ""
            if last is None:
                last, vol, high, note = main_db_facts(ticker)
            wanted = holding is None and rank and (rank <= settings.top_n or replaces)
            barred = sec_bar(sym2015, ticker) if wanted else ""
            p = tp.make_plan(ticker, sym2015, rank, count, last, vol, settings, cal, holding, barred, high, replaces)
            if note:
                p.notes.append(note)
            return p

        held = {h.ticker: h for h in tp.holdings(conn, pc["account"])}
        if args.symbols:
            for asked in args.symbols:
                ticker = asked.upper()
                renamed = ticker not in to_2015 and ticker in tickers and tickers[ticker] != ticker
                if renamed:
                    ticker = tickers[ticker]
                p = plan_for(ticker, to_2015.get(ticker), held.get(ticker))
                if renamed:
                    p.notes.append(f"{asked.upper()} now trades as {ticker}, so this is about {ticker}.")
                (plan.holdings if ticker in held else plan.asked).append(p)
        else:
            plan.holdings = [plan_for(t, to_2015.get(t), h) for t, h in held.items()]
            for sym in latest.index:
                if len(plan.buys) >= settings.top_n:
                    break
                ticker = tickers.get(sym)
                if ticker is None:
                    plan.skipped.append(f"{sym} (#{ranks[sym]}): no known ticker today")
                    continue
                p = plan_for(ticker, sym, replaces=True)   # below the top_n only once a higher one is left out
                if p.kind != "buy":
                    plan.skipped.append(f"{ticker} (#{ranks[sym]}): {p.why}")
                    continue
                plan.buys.append(p)
        if unchecked:
            plan.notes.append("SEC filings could not be checked for " + "; ".join(unchecked) + ".")
        if not sec_on and not args.symbols:
            plan.notes.append("SEC filings were not checked (--offline or plan.sec_check is off).")

        text = tp.render(plan)
        say(text)
        stored = tp.save(conn, plan, db.now_utc())
        say(f"\nStored {stored} new plan row(s) for `python main.py plan-score`.")
    if not args.symbols:
        REPORTS.mkdir(exist_ok=True)
        (REPORTS / "trade_plan.md").write_text("```text\n" + text + "\n```\n", encoding="utf-8")


def cmd_plan_score(cfg, args):
    """How stored trade plans turned out (tradebot/plan.py)."""
    from tradebot import plan as tp

    conn = db.connect(cfg["db_path"])
    db.init_db(conn)
    if not conn.execute("SELECT COUNT(*) FROM plans").fetchone()[0]:
        print("No plans stored yet. Run: python main.py plan")
        return
    mpath = cfg["model"]["prices_path"]
    mconn = db.connect(mpath) if Path(mpath).exists() else None

    def opens_for(sym):
        bars = db.load_ohlcv(mconn, [sym]) if mconn is not None else pd.DataFrame()
        if bars.empty:
            bars = db.load_ohlcv(conn, [sym])
        return bars.set_index("date")["open"] if len(bars) else pd.Series(dtype=float)

    bench = cfg["benchmark"]
    table = tp.score(conn, opens_for, opens_for(bench))
    if table.empty:
        print("No plan can be scored yet: the open each one would sell at hasn't happened.")
        return
    print(f"How the stored plans turned out, from the buy open to the sale open, minus {bench} over the same opens.")
    print("'sell' rows show what selling gave up: a positive number there means selling was the wrong call.\n")
    with pd.option_context("display.float_format", "{:+.2%}".format, "display.width", 160):
        print(table.to_string(index=False))
    print("\nIf the estimates are honest, about 80% of sale prices fall inside their ranges and about 50% above "
          "their estimates.\nPlans made on neighbouring days overlap, so they are not separate pieces of evidence.")


def cmd_news_archive(cfg, args):
    """Download the historical news the news test needs. Safe to re-run: finished months are skipped."""
    from tradebot import news_archive

    nt = cfg["news_test"]
    secrets = load_secrets()
    if not secrets["alpaca_key"] or not secrets["alpaca_secret"]:
        sys.exit("The news archive needs ALPACA_API_KEY / ALPACA_SECRET_KEY in .env")
    symbols = sorted(set(nt["universe"]) | set(nt.get("aliases") or {}))
    start = (pd.Timestamp(nt["start"]) - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    conn = news_archive.connect(ROOT / nt["archive_path"])
    print(f"Downloading news tagged with {len(symbols)} tickers since {start}")
    fetched = news_archive.download(conn, secrets["alpaca_key"], secrets["alpaca_secret"],
                                    symbols, start)
    stored = conn.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
    print(f"Fetched {fetched} articles this run; {stored} stored in {nt['archive_path']}")


def cmd_news_test(cfg, args):
    """Research only: nothing here trades."""
    from tradebot import news_archive, newstest

    nt = cfg["news_test"]
    archive = ROOT / nt["archive_path"]
    if not archive.exists():
        sys.exit("No news archive yet. Run: python main.py news-archive")
    record = manifest.build("news-test", nt["universe"])
    articles = news_archive.load_articles(news_archive.connect(archive))
    conn = db.connect(cfg["db_path"])
    prices = db.load_ohlcv(conn, nt["universe"])
    have = set(prices["symbol"])
    missing = [s for s in nt["universe"] if s not in have]
    if len(have) < 10:
        sys.exit("Too few symbols have prices. Run: python main.py fetch " + " ".join(nt["universe"]))
    result = newstest.run(articles, prices, universe=[s for s in nt["universe"] if s in have],
                          aliases=nt.get("aliases") or {}, start=nt["start"], no_prices=missing,
                          settings=newstest.Settings(cost_bps=cfg["backtest"]["cost_bps"]))
    _save_report(REPORTS / "news_test_report.md", newstest.render(result), record)


def _save_report(path, report: str, record: dict) -> None:
    """Print a Markdown test report and save it with its run record (tradebot/manifest.py)."""
    report = manifest.append(report, record, path)
    print(report)
    REPORTS.mkdir(exist_ok=True)
    path.write_text(report + "\n", encoding="utf-8")
    print(f"\nSaved {path}, and its run record in {manifest.write(record, path).name}")


def _in_cooldown(conn, symbol, risk) -> bool:
    stopped = db.last_stop_date(conn, symbol)
    if stopped is None:
        return False
    bars_since = int((db.load_close(conn, symbol).index > pd.Timestamp(stopped)).sum())
    return bars_since < risk["stop_cooldown_bars"]


def _record_earlier_orders(conn, broker, say) -> None:
    """Look up orders sent on earlier runs and record how they ended."""
    waiting = db.open_trades(conn, broker.account_name)
    if not waiting:
        return
    say("Earlier orders:")
    for trade_id, ts, symbol, side, order_id in waiting:
        info = broker.order_info(order_id)
        if info is None:
            say(f"  {side:<5} {symbol:<6} sent {ts[:10]}: the broker has no record of it")
            continue
        db.update_trade(conn, trade_id, info.status, info.filled_qty, info.filled_avg_price)
        if info.filled_qty and info.filled_avg_price:
            say(f"  {side:<5} {symbol:<6} sent {ts[:10]}: {info.status}: "
                f"{info.filled_qty:g} @ ${info.filled_avg_price:,.2f}")
        else:
            say(f"  {side:<5} {symbol:<6} sent {ts[:10]}: {info.status}")


def _rank_freshness(mconn, bot) -> dict[str, str | None]:
    """The dates the stale-data guard checks when the paper account follows a rank bot."""
    prices = mconn.execute("SELECT MAX(date) FROM prices").fetchone()[0]
    scores = mconn.execute("SELECT MAX(date) FROM model_scores WHERE model = ?", (bot.model,)).fetchone()[0]
    return {"model prices": prices, f"{bot.model} scores": scores}


def cmd_paper(cfg, args):
    from tradebot.broker import AlpacaBroker, enum_text

    secrets = load_secrets()
    pb = cfg["paper_bot"]
    follow = pb.get("follow")
    bot = mconn = None
    if follow:      # the paper account copies a league rank bot: its model, picks, position cap and stop
        try:
            bot = paper_rank.followed_bot(cfg, follow)
        except ValueError as e:
            sys.exit(str(e))
        mconn = db.connect(cfg["model"]["prices_path"])
        db.init_db(mconn)
    risk = bot.risk if bot else cfg["risk"]
    strategy = follow or pb["strategy"]
    conn = db.connect(cfg["db_path"])
    db.init_db(conn)

    title = "paper --execute" if args.execute else "paper (dry run)"
    with RunLog(LOGS / "paper_trading.log", title) as say:
        try:
            check_live_allowed(secrets["alpaca_paper"], risk)
            check_live_allowed(secrets["alpaca_paper"], cfg["risk"])   # the global switch always counts
            broker = AlpacaBroker(secrets["alpaca_key"], secrets["alpaca_secret"],
                                  paper=secrets["alpaca_paper"])
        except (RiskViolation, RuntimeError) as e:
            sys.exit(str(e))
        acct = broker.account()
        db.log_equity(conn, broker.account_name, acct["equity"], acct["cash"])
        say(f"[{broker.account_name}] equity ${acct['equity']:,.2f}  cash ${acct['cash']:,.2f}")
        _record_earlier_orders(conn, broker, say)
        held = broker.position_details()
        try:      # keeps the dashboard's numbers current; never allowed to stop a trading run
            sync_account(conn, broker, held)
        except Exception as e:  # noqa: BLE001
            say(f"Note: could not save account history for the dashboard ({type(e).__name__}: {e})")

        # Two guards, two strengths. Old prices make every signal untrustworthy,
        # so only stop-loss exits pass. A big down day blocks adding risk, but
        # sells that reduce it still go through.
        stale = daily_loss = None
        paused = db.is_paused(conn)
        expected = broker.last_completed_session()    # by the exchange's calendar, not this PC's
        try:
            if bot:
                check_data_fresh(_rank_freshness(mconn, bot), expected)
            else:
                check_data_fresh({s: db.last_price_date(conn, s) for s in pb["symbols"]}, expected)
        except RiskViolation as e:
            stale = str(e) + (" Run model-fetch and model-score first." if bot else "")
        try:
            check_daily_loss(acct["equity"], acct["last_equity"], risk)
        except RiskViolation as e:
            daily_loss = str(e)

        stops = triggered_stops({s: p.unrealized_plpc for s, p in held.items()}, risk)
        for sym, pl in stops.items():
            say(f"  STOP  {sym:<6} {pl:+.1%} (limit {-stop_loss_pct(risk):+.1%})")

        rank_plan = None
        if bot:
            say(f"Following {bot.name}: the {bot.top_n} stocks the {bot.model} model scores highest, "
                f"re-picked every {bot.rebalance_days} trading days, at most {risk['max_position_pct']:.0%} each, "
                f"stop-loss at {-stop_loss_pct(risk):+.1%}.")
            tickers = paper_rank.read_ticker_map(ROOT / pb.get("tickers", "universes/sp500_2016_tickers_today.csv"))
            try:
                rank_plan = paper_rank.plan(
                    conn, mconn, bot, {s: p.market_value for s, p in held.items()}, set(stops), expected, tickers,
                    lambda symbols, start: paper_rank.today_closes(symbols, start, secrets["alpaca_key"],
                                                                   secrets["alpaca_secret"]),
                    stale=bool(stale))
            except Exception as e:  # noqa: BLE001 - a failed re-pick must never hold back a stop-loss exit
                problem = f"{type(e).__name__}: {e}"
                rank_plan = paper_rank.RankPlan(day=None, why=f"the re-pick could not be planned ({problem}); "
                                                "only stop-loss exits this run",
                                                targets={s: 0.0 for s in stops})
                if args.execute:
                    _alert(cfg, conn, "warning", "Paper bot could not plan its re-pick", problem, "paper")
            targets, close_unlisted = rank_plan.targets, rank_plan.close_unlisted
            say(f"Scores of {rank_plan.day}: {rank_plan.why}.")
            if rank_plan.repick:
                say(f"Picks ({len(rank_plan.picks)}): " + ", ".join(
                    sym if sym == today else f"{sym}->{today}" for sym, today, _ in rank_plan.picks))
                for line in rank_plan.skipped:
                    say(f"  skipped {line}")
        else:
            targets = _current_targets(cfg, conn, pb["strategy"], pb["symbols"])
            cooling = [s for s in targets if s not in stops and _in_cooldown(conn, s, risk)]
            for sym in targets:
                if sym in stops or sym in cooling:
                    targets[sym] = 0.0
            say(f"Targets ({pb['strategy']}): " + ", ".join(f"{s} {t:.2f}" for s, t in targets.items()))
            if cooling:
                say(f"Held at 0 during the stop-loss cooldown: {', '.join(cooling)}")
            close_unlisted = pb.get("close_unlisted", True)

        orders = plan_orders(targets, {s: p.market_value for s, p in held.items()},
                             acct["equity"], risk, close_unlisted=close_unlisted)
        if stale:
            say(f"Blocked: {stale}")
            say("Only stop-loss exits are allowed.")
            orders = [o for o in orders if o.symbol in stops and o.side == "close"]
        elif daily_loss:
            say(f"Blocked: {daily_loss}")
            say("Sells and stop-loss exits still go through.")
            orders = [o for o in orders if o.side != "buy"]
        if paused:
            say("Paused (set from the dashboard or `python main.py pause`): no buys.")
            say("Sells and stop-loss exits still go through. `python main.py resume` lifts it.")
            orders = [o for o in orders if o.side != "buy"]
        if args.execute and stale:
            _alert(cfg, conn, "warning", "Paper bot did not trade: prices are out of date", stale, "paper")
        elif args.execute and daily_loss:
            _alert(cfg, conn, "warning", "Daily loss limit hit: no new buys today", daily_loss, "paper")

        # An order from an earlier run that hasn't filled yet (e.g. sent after
        # the close) is not in the positions, so the plan would repeat it.
        pending = broker.open_order_symbols()
        for o in orders:
            if o.symbol in pending:
                say(f"  skip  {o.symbol:<6} an earlier order is still open, so no new {o.side} order")
        orders = [o for o in orders if o.symbol not in pending]
        orders.sort(key=lambda o: o.side == "buy")   # sells first, so buys never lean on margin

        def record_pick():
            # A re-pick counts as done once its orders are out. One cut short by the daily loss limit or
            # the pause switch is not recorded, so the next run picks again instead of waiting 5 days.
            if args.execute and rank_plan and rank_plan.repick and not (daily_loss or paused):
                db.set_setting(conn, paper_rank.LAST_PICK, rank_plan.day)

        if not orders:
            say("No orders to send." if (stale or daily_loss or pending or paused)
                else "Portfolio already on target. No orders.")
            record_pick()
            return
        say("Planned orders:")
        for o in orders:
            say(f"  {o.side:<5} {o.symbol:<6} ${o.notional:>10,.2f}   "
                f"(have ${o.current_value:,.0f} -> want ${o.target_value:,.0f})")
        if not args.execute:
            say("Dry run: nothing was sent. Use --execute to send these orders.")
            return
        if not broker.is_market_open():
            say("Market closed: orders will wait for the next open.")

        failed = []
        for o in orders:
            side = "sell" if o.side == "close" else o.side
            try:
                resp = (broker.close_position(o.symbol) if o.side == "close"
                        else broker.submit_notional(o.symbol, o.side, o.notional))
            except Exception as e:  # noqa: BLE001 - one bad order must not strand the others
                failed.append(o.symbol)
                say(f"  FAILED {side} {o.symbol}: {type(e).__name__}: {e}")
                continue
            order_id = str(getattr(resp, "id", ""))
            db.log_trade(conn, broker.account_name, o.symbol, side, notional=o.notional,
                         strategy=strategy, order_id=order_id,
                         notes="stop-loss" if o.symbol in stops else None,
                         status=enum_text(getattr(resp, "status", None)))
            if o.symbol in stops:
                db.log_stop(conn, o.symbol,
                            db.last_price_date(conn, o.symbol) or expected or db.now_utc()[:10],
                            stops[o.symbol])
                _alert(cfg, conn, "warning", f"Stop-loss: selling {o.symbol} ({stops[o.symbol]:+.1%})",
                       f"{o.symbol} fell {stops[o.symbol]:+.1%} from its entry price (limit "
                       f"{-stop_loss_pct(risk):+.1%}). The sell order was sent and fills at the next open. "
                       f"The bot stays out of {o.symbol} for {risk['stop_cooldown_bars']} trading days.",
                       "paper")
            say(f"  sent {side} {o.symbol} ${o.notional:,.2f}  (order {order_id})")
        say(f"Result: {len(orders) - len(failed)} of {len(orders)} orders sent.")
        if failed:
            sys.exit(f"{len(failed)} order(s) failed: {', '.join(failed)}")
        record_pick()


def cmd_log_trade(cfg, args):
    conn = db.connect(cfg["db_path"])
    db.init_db(conn)
    followed = None if args.followed_ai is None else int(args.followed_ai == "yes")
    tid = db.log_trade(conn, args.account, args.symbol, args.side, qty=args.qty,
                       price=args.price, notional=args.qty * args.price, fees=args.fees,
                       strategy=args.strategy, followed_ai=followed, notes=args.notes)
    print(f"Logged trade #{tid}: {args.side} {args.qty} {args.symbol.upper()} @ {args.price} ({args.account})")


def cmd_daily(cfg, args):
    """Unattended daily run (what the scheduled task starts). See tradebot/daily.py."""
    from tradebot.broker import AlpacaBroker
    from tradebot.daily import daily_run

    secrets = load_secrets()
    conn = db.connect(cfg["db_path"])
    db.init_db(conn)
    try:
        broker = AlpacaBroker(secrets["alpaca_key"], secrets["alpaca_secret"], paper=secrets["alpaca_paper"])
        sessions = broker.trading_days()
    except Exception as e:  # noqa: BLE001 - recorded, then stop: without the calendar we can't know
        problem = f"Could not read the exchange calendar ({type(e).__name__}: {e}); nothing was run."
        _alert(cfg, conn, "error", "Daily run could not start", problem, "daily")
        with RunLog(LOGS / "daily_run.log", "daily run"):
            sys.exit(problem)
    today = datetime.now(timezone.utc).astimezone(ZoneInfo("America/New_York")).date().isoformat()
    results = daily_run(ROOT, sessions, today, conn=conn,
                        alert=lambda level, title, detail: _alert(cfg, conn, level, title, detail, "daily"),
                        summary=bool((cfg.get("alerts") or {}).get("daily_summary", True)))
    if any(code != 0 for _, code in results):
        sys.exit(1)


def run_daily_guarded(args):
    """Start `cmd_daily`, recording any crash in logs/daily_run.log and as an alert.

    The scheduled task runs under pythonw: there is no console, so an error raised before
    the run's own log opens (reading config.yaml, .env, opening the database) used to vanish
    with nothing but exit code 1 in Task Scheduler. Exits with code 1 after recording it.
    """
    import traceback

    cfg = None
    try:
        cfg = load_config()
        cmd_daily(cfg, args)
    except Exception as e:  # noqa: BLE001 - record anything, then still fail the task
        with RunLog(LOGS / "daily_run.log", "daily run") as say:
            say(f"Crashed: {type(e).__name__}: {e}. Nothing after this point ran.")
            for line in traceback.format_exc().rstrip().splitlines():
                say(f"    {line}")
        try:
            conn = db.connect(cfg["db_path"] if cfg else str(ROOT / "data" / "trading.db"))
            db.init_db(conn)
        except Exception:  # noqa: BLE001 - the database may be the thing that failed
            conn = None
        detail = f"{type(e).__name__}: {e}\nFull traceback in logs\\daily_run.log."
        if conn is not None:
            _alert(cfg or {}, conn, "error", "Daily run crashed", detail, "daily")
        else:
            try:
                with open(LOGS / "alerts.log", "a", encoding="utf-8") as fh:
                    fh.write(f"{datetime.now().astimezone():%Y-%m-%d %H:%M:%S %z}  ERROR   "
                             f"Daily run crashed (database unavailable, alert not stored)\n    {detail}\n")
            except OSError:
                pass
        sys.exit(1)


def _model_setup(cfg):
    model = cfg.get("model")
    if not model:
        sys.exit("config.yaml has no `model` section.")
    conn = db.connect(model["prices_path"])
    db.init_db(conn)
    return model, conn


def _fundamental_inputs(cfg, close, say):
    """The company-filing inputs for every stock and day (tradebot/fundamentals.py)."""
    from tradebot import fundamentals
    fc = cfg.get("fundamentals")
    if not fc:
        sys.exit("A model asks for company filings, but config.yaml has no `fundamentals` section.")
    fconn = fundamentals.connect(fc["path"])
    history = fundamentals.load_history(fconn)
    if history.empty:
        sys.exit("No company filings stored yet. Run: python main.py fundamentals-fetch")
    links = fundamentals.read_links(fc["ciks"], fc.get("successors"))
    have = {cik for cik, n in fconn.execute("SELECT cik, facts FROM companies") if n > 0}
    covered = sum(1 for chain in links.values() if any(cik in have for cik, _, _ in chain))
    moved = sum(1 for chain in links.values() if len(chain) > 1)
    notes: dict = {}
    inputs = fundamentals.compute(history, links, close, int(fc.get("max_age_days", 365)),
                                  int(fc.get("float_max_age_days", 730)), notes)
    held = notes.get("float_held_back", [])
    say(f"Company filings: {covered} of {len(links)} tickers have filing data ({moved} follow their company to "
        f"a later SEC number), filed up to {history['filed'].max()}. {len(held)} reported floats held back "
        "as likely scale errors" + (": " + ", ".join(f"{s} {d}" for s, d, _ in held) if held else "") + ".")
    return inputs, (f"{covered} of the {len(links)} tickers have filing data; {moved} follow their company to a "
                    f"later SEC number after a reorganisation; {len(held)} reported floats were held back as "
                    "likely scale errors")


def _model_dataset(model, conn, say, cfg=None):
    from tradebot import modeldata, rankmodel
    panels, breaks = modeldata.load_clean_panels(conn, model.get("break_ratio"))
    if not panels:
        sys.exit("No prices for the model yet. Run: python main.py model-fetch")
    extra, companies = None, None
    if rankmodel.needs_fundamentals(model):
        extra, companies = _fundamental_inputs(cfg or {}, panels["close"], say)
    data = rankmodel.build_dataset(panels, int(model["horizon_days"]), extra)
    data.fund_companies = companies
    say(f"{len(data.symbols)} stocks, {len(data.days):,} days of prices, "
        f"{data.days[0]:%Y-%m-%d} to {data.days[-1]:%Y-%m-%d}. "
        f"{len(breaks)} series end early at a data break.")
    return panels, data, breaks


def cmd_model_fetch(cfg, args):
    """Download or refresh the wide universe's prices from Alpaca (their own database)."""
    from tradebot import modeldata

    model, conn = _model_setup(cfg)
    secrets = load_secrets()
    if not secrets["alpaca_key"] or not secrets["alpaca_secret"]:
        sys.exit("model-fetch needs ALPACA_API_KEY / ALPACA_SECRET_KEY in .env")
    with RunLog(LOGS / "model.log", "model-fetch") as say:
        def fetch(symbols, start):
            return modeldata.fetch_bars(symbols, start, secrets["alpaca_key"], secrets["alpaca_secret"],
                                        model.get("asof"))
        modeldata.update_prices(conn, cfg["universes"][model["universe"]], model["start"], model.get("asof"),
                                fetch, say, full=args.full)


def cmd_fundamentals_fetch(cfg, args):
    """Download or refresh the company filings (SEC EDGAR) for the model's universe."""
    from tradebot import fundamentals

    fc = cfg.get("fundamentals")
    if not fc:
        sys.exit("config.yaml has no `fundamentals` section.")
    conn = fundamentals.connect(fc["path"])
    ciks = fundamentals.all_ciks(fundamentals.read_links(fc["ciks"], fc.get("successors")))
    with RunLog(LOGS / "model.log", "fundamentals-fetch") as say:
        result = fundamentals.update(conn, ciks, fundamentals.Sec(load_secrets()["sec_user_agent"]),
                                     say, full=args.full)
    if result["failed"]:
        sys.exit(f"{len(result['failed'])} companies could not be downloaded; the next run tries them again.")


def _clear_scores(conn, say):
    import shutil
    conn.execute("DELETE FROM model_scores")
    conn.commit()
    shutil.rmtree(ROOT / "data" / "models", ignore_errors=True)
    say("Stored scores and saved models were deleted; everything is computed again.")


def cmd_model_score(cfg, args):
    """Score every stock for each day from model.first_test_year on that has no score yet."""
    from tradebot import rankmodel

    model, conn = _model_setup(cfg)
    with RunLog(LOGS / "model.log", "model-score") as say:
        if args.rebuild:
            _clear_scores(conn, say)
        _, data, _ = _model_dataset(model, conn, say, cfg)
        added = rankmodel.update_scores(conn, data, model, ROOT / "data" / "models", say)
        say("New scores: " + ", ".join(f"{name} {count:,}" for name, count in added.items()) +
            f". Scored up to {data.days[-1]:%Y-%m-%d}.")


def cmd_model_test(cfg, args):
    """Walk-forward test of the ranking model. Research only: nothing here trades."""
    from tradebot import rankmodel

    model, conn = _model_setup(cfg)
    fc = cfg.get("fundamentals") or {}
    files = [fc[key] for key in ("ciks", "successors") if fc.get(key)] if rankmodel.needs_fundamentals(model) else []
    record = manifest.build("model-test", cfg["universes"][model["universe"]], files, {"rebuild": args.rebuild})
    with RunLog(LOGS / "model.log", "model-test") as say:
        if args.rebuild:
            _clear_scores(conn, say)
        panels, data, breaks = _model_dataset(model, conn, say, cfg)
        rankmodel.update_scores(conn, data, model, ROOT / "data" / "models", say)
        plan = rankmodel.folds(data, int(model["first_test_year"]))
        if not plan:
            sys.exit("Not enough history before model.first_test_year to train a model.")
        test_days = data.days[data.days.year >= int(model["first_test_year"])]
        top_n, cost_bps = int(model.get("top_n", 25)), float(cfg["backtest"]["cost_bps"])
        results = {name: rankmodel.evaluate(rankmodel.load_scores(conn, name), data, top_n, cost_bps)
                   for name in model["models"]}
        last = panels["close"].apply(lambda column: column.last_valid_index())
        info = {"symbols": len(data.symbols), "ended": int((last < data.days[-1]).sum()),
                "first_bar": f"{data.days[0]:%Y-%m-%d}", "last_bar": f"{data.days[-1]:%Y-%m-%d}",
                "horizon": data.horizon, "top_n": top_n, "cost_bps": cost_bps,
                "break_ratio": model.get("break_ratio"), "breaks": breaks,
                "model_groups": {name: rankmodel.model_spec(name, settings)[1]
                                 for name, settings in model["models"].items()}}
        if rankmodel.needs_fundamentals(model):
            from tradebot import fundamentals
            info.update(fund_coverage=rankmodel.input_coverage(data, fundamentals.NAMES, test_days),
                        fund_companies=data.fund_companies, twins=rankmodel.twins(model))
        report = rankmodel.render(results, rankmodel.single_inputs(data, test_days),
                                  rankmodel.look_ahead_example(panels, data, test_days), plan, info)
    _save_report(REPORTS / "model_test_report.md", report, record)


def _kronos_setup(cfg):
    kc = cfg.get("kronos")
    if not kc:
        sys.exit("config.yaml has no `kronos` section.")
    model, conn = _model_setup(cfg)
    return kc, model, conn


def cmd_kronos_score(cfg, args):
    """Score every day from kronos.first_day on that has no Kronos score yet (tradebot/kronos_model.py)."""
    from tradebot import kronos_model, modeldata

    kc, model, conn = _kronos_setup(cfg)
    with RunLog(LOGS / "model.log", "kronos-score") as say:
        panels, _ = modeldata.load_clean_panels(conn, model.get("break_ratio"))
        if not panels:
            sys.exit("No prices for the model yet. Run: python main.py model-fetch")
        kronos_model.score_days(conn, panels, kc, say=say, limit=args.limit)
        last = conn.execute("SELECT MAX(date) FROM model_scores WHERE model = ?", (kc["name"],)).fetchone()[0]
        say(f"Kronos scored up to {last}.")


def cmd_kronos_test(cfg, args):
    """Kronos against the ranking models on the same days, with its pass mark. Research only."""
    from tradebot import kronos_model, modeldata, rankmodel

    kc, model, conn = _kronos_setup(cfg)
    if not conn.execute("SELECT 1 FROM model_scores WHERE model = ? LIMIT 1", (kc["name"],)).fetchone():
        sys.exit("No Kronos scores yet. Run: python main.py kronos-score")
    record = manifest.build("kronos-test", cfg["universes"][model["universe"]])
    with RunLog(LOGS / "model.log", "kronos-test") as say:
        panels, _ = modeldata.load_clean_panels(conn, model.get("break_ratio"))
        data = rankmodel.build_dataset(panels, int(model["horizon_days"]))
        top_n, cost_bps = int(model.get("top_n", 25)), float(cfg["backtest"]["cost_bps"])
        results, days = kronos_model.evaluate(conn, data, kc, list(model["models"]), top_n, cost_bps)
        problems = kronos_model.audit(conn, kc, panels)
        info = {"symbols": len(data.symbols), "horizon": data.horizon, "top_n": top_n, "cost_bps": cost_bps}
        report = kronos_model.render(results, days, kc, info, problems)
    _save_report(REPORTS / "kronos_test_report.md", report, record)
    if problems:
        sys.exit("The point-in-time audit failed: see the report.")


def cmd_league(cfg, args):
    """Replay every league bot from stored prices and print the leaderboard."""
    from tradebot.league import run_league

    conn = db.connect(cfg["db_path"])
    db.init_db(conn)
    with RunLog(LOGS / "league.log", "league") as say:
        try:
            board = run_league(conn, cfg, say)
        except ValueError as e:
            sys.exit(f"League settings problem: {e}")
        if board.empty:
            say("Nothing to show yet. Run `python main.py fetch` first.")
            return
        pct = lambda v, signed=True: "n/a" if v is None or pd.isna(v) else (f"{v:+.1%}" if signed else f"{v:.0%}")  # noqa: E731
        num = lambda v: "n/a" if v is None or pd.isna(v) else f"{v:.2f}"  # noqa: E731
        say(f"Prices up to {db.last_price_date(conn, cfg['benchmark'])}. Every bot started with "
            f"${(cfg.get('league') or {}).get('start_cash', 100_000):,.0f}.")
        say("LIVE = after the bot's settings were fixed (real evidence). "
            "HISTORY = backtest before that (settings chosen with hindsight).")
        say(f"{'bot':<23}{'symbols':>8}{'invested':>10}{'live days':>11}{'live':>9}{'SPY live':>10}"
            f"{'hist/yr':>9}{'SPY/yr':>8}{'Sharpe':>8}{'worst drop':>12}{'trades':>8}")
        for row in board.itertuples():
            say(f"{row.bot:<23}{row.symbols:>8}{pct(row.invested, False):>10}{row.live_days:>11}"
                f"{pct(row.live_return):>9}{pct(row.spy_live_return):>10}{pct(row.history_cagr):>9}"
                f"{pct(row.spy_history_cagr):>8}{num(row.history_sharpe):>8}"
                f"{pct(row.history_max_drawdown):>12}{row.trades:>8}")


def cmd_pause(cfg, args):
    conn = db.connect(cfg["db_path"])
    db.init_db(conn)
    pausing = args.cmd == "pause"
    db.set_setting(conn, "paused", "1" if pausing else "0")
    print("Paused: the paper bot will not buy. Sells and stop-loss exits still go through."
          if pausing else "Resumed: the paper bot can buy again on its next run.")


def cmd_alerts(cfg, args):
    conn = db.connect(cfg["db_path"])
    db.init_db(conn)
    recent = db.alerts_df(conn, limit=args.limit)
    if recent.empty:
        print("No alerts so far.")
        return
    for row in recent.iloc[::-1].itertuples():
        print(f"{row.ts[:16].replace('T', ' ')} UTC  {row.level.upper():<7} {row.title}"
              f"   [sent to: {row.delivered or 'nowhere'}]")
        for line in (row.detail or "").splitlines():
            print(f"    {line}")
        if row.failed:
            print(f"    not sent: {row.failed}")


def cmd_alert_test(cfg, args):
    """Send a test alert through every channel that is switched on, and say what happened."""
    from tradebot.alerts import configured_channels

    load_secrets()                         # reads .env, where the phone channels are set
    conn = db.connect(cfg["db_path"])
    db.init_db(conn)
    channels = configured_channels(cfg)
    if not channels:
        sys.exit("No alert channel is switched on. See the `alerts` section of README.md.")
    print(f"Sending a test alert to: {', '.join(channels)}")
    alert_id = raise_alert(conn, "info", "Trading assistant: test alert",
                           "If you can read this, alerts work on this channel.", "test",
                           cfg=cfg, log_path=LOGS / "alerts.log")
    delivered, failed = conn.execute("SELECT delivered, failed FROM alerts WHERE id = ?", (alert_id,)).fetchone()
    print(f"Delivered: {delivered or 'none'}")
    if failed:
        sys.exit(f"Not delivered: {failed}")


def cmd_dashboard(cfg, args):
    """Start the web dashboard and open it in the browser (Ctrl+C here stops it)."""
    import subprocess
    sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(ROOT / "dashboard.py")], cwd=ROOT))


def cmd_report(cfg, args):
    conn = db.connect(cfg["db_path"])
    db.init_db(conn)
    t = db.trades_df(conn)
    if t.empty:
        print("No trades logged yet.")
        return
    print(t.groupby(["account", "side"]).agg(trades=("id", "count"), notional=("notional", "sum")).to_string())
    manual = t[t["account"] == "fidelity_manual"]
    if not manual.empty and manual["followed_ai"].notna().any():
        rate = manual["followed_ai"].mean()
        print(f"\nManual trades that followed the AI signal: {rate:.0%}")
    snaps = pd.read_sql_query("SELECT * FROM equity_snapshots ORDER BY ts", conn)
    if not snaps.empty:
        print("\nLatest equity:")
        print(snaps.groupby("account").tail(1).to_string(index=False))


def build_parser():
    p = argparse.ArgumentParser(description="AI trading assistant")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    f = sub.add_parser("fetch"); f.add_argument("symbols", nargs="*")
    f.add_argument("--full", action="store_true", help="re-download full history instead of resuming")
    f.add_argument("--source", choices=["yahoo", "alpaca"], default="yahoo",
                   help="alpaca: for stocks Yahoo no longer serves, such as delisted ones")
    q = sub.add_parser("quote"); q.add_argument("symbols", nargs="*")
    b = sub.add_parser("backtest"); b.add_argument("symbol"); b.add_argument("strategy", choices=list(STRATEGIES))
    b.add_argument("--no-stop", action="store_true", help="leave out the stop-loss")
    sub.add_parser("backtest-all")
    w = sub.add_parser("walk-forward", help="out-of-sample test with per-fold parameter selection")
    w.add_argument("symbols", nargs="*")
    w.add_argument("--strategy", choices=[n for n in STRATEGIES if n != "buy_and_hold"])
    w.add_argument("--verbose", action="store_true", help="print each fold")
    w.add_argument("--no-stop", action="store_true", help="leave out the stop-loss")
    s = sub.add_parser("signals"); s.add_argument("--strategy", choices=list(STRATEGIES))
    r = sub.add_parser("research", help="LLM reads recent news and writes a stance with reasons")
    r.add_argument("symbols", nargs="*")
    r.add_argument("--refresh", action="store_true", help="ask the model again even if nothing changed")
    r.add_argument("--show-prompt", action="store_true",
                   help="print what would be sent to the model, and send nothing")
    sub.add_parser("research-score", help="compare past research notes with what prices did next")
    ev = sub.add_parser("events", help="LLM reads new earnings releases filed with the SEC (advisory)")
    ev.add_argument("--find-only", action="store_true", help="look for new releases, read nothing")
    sub.add_parser("events-score", help="score the LLM's notes on earnings releases against later prices")
    vd = sub.add_parser("verdict", help="a verdict on a stock from every signal, its SEC filings and fixed rules")
    vd.add_argument("symbols", nargs="+")
    vd.add_argument("--no-llm", action="store_true", help="do not ask Gemini for a new research note")
    vd.add_argument("--offline", action="store_true", help="use the stored prices; fetch nothing new")
    sub.add_parser("verdict-score", help="how past verdicts turned out against the benchmark")
    pl = sub.add_parser("plan", help="a buy list with prices and dates, and keep or sell for the stocks you hold")
    pl.add_argument("symbols", nargs="*", help="only these stocks (default: your holdings and the buy list)")
    pl.add_argument("--account", type=float, help="your account's total value in $, for position sizes")
    pl.add_argument("--offline", action="store_true", help="use stored prices; no calendar, prices or SEC lookups")
    sub.add_parser("plan-score", help="how past trade plans turned out against the benchmark")
    sub.add_parser("news-archive", help="download historical news for the news test (resumable)")
    sub.add_parser("news-test", help="walk-forward test: does past news predict the next session?")
    pp = sub.add_parser("paper"); pp.add_argument("--execute", action="store_true")
    lt = sub.add_parser("log-trade", help="record a manual (e.g. Fidelity) trade")
    lt.add_argument("side", choices=["buy", "sell"])
    lt.add_argument("symbol"); lt.add_argument("qty", type=float); lt.add_argument("price", type=float)
    lt.add_argument("--account", default="fidelity_manual")
    lt.add_argument("--fees", type=float, default=0.0)
    lt.add_argument("--strategy")
    lt.add_argument("--followed-ai", choices=["yes", "no"])
    lt.add_argument("--notes")
    sub.add_parser("report")
    sub.add_parser("league", help="replay every league bot from stored prices; print the leaderboard")
    ks = sub.add_parser("kronos-score", help="score the days Kronos has not scored yet (the first run takes hours)")
    ks.add_argument("--limit", type=int, help="score at most this many days, then stop")
    sub.add_parser("kronos-test", help="test Kronos against the ranking models on the same days")
    mf = sub.add_parser("model-fetch", help="download or refresh the ranking model's prices (Alpaca)")
    mf.add_argument("--full", action="store_true", help="download the whole history again")
    ff = sub.add_parser("fundamentals-fetch",
                        help="download or refresh company filings (SEC EDGAR) for the ranking model")
    ff.add_argument("--full", action="store_true", help="download every company again")
    for name, text in (("model-score", "score every stock for the days not scored yet"),
                       ("model-test", "walk-forward test of the ranking model, with a report")):
        mp = sub.add_parser(name, help=text)
        mp.add_argument("--rebuild", action="store_true",
                        help="delete stored scores and saved models first (needed after changing model settings)")
    sub.add_parser("pause", help="stop the paper bot from buying (sells and stop-losses still run)")
    sub.add_parser("resume", help="let the paper bot buy again")
    al = sub.add_parser("alerts", help="show recent alerts"); al.add_argument("--limit", type=int, default=20)
    sub.add_parser("alert-test", help="send a test alert through every channel that is switched on")
    sub.add_parser("dashboard", help="start the web dashboard")
    sub.add_parser("daily", help="the whole day in one go: prices, model, paper --execute, research, events, "
                                 "league, plan (for the scheduled task)")
    return p


COMMANDS = {
    "init": cmd_init, "fetch": cmd_fetch, "quote": cmd_quote, "backtest": cmd_backtest,
    "backtest-all": cmd_backtest_all, "walk-forward": cmd_walk_forward,
    "signals": cmd_signals, "research": cmd_research, "research-score": cmd_research_score,
    "news-archive": cmd_news_archive, "news-test": cmd_news_test,
    "events": cmd_events, "events-score": cmd_events_score,
    "verdict": cmd_verdict, "verdict-score": cmd_verdict_score,
    "plan": cmd_plan, "plan-score": cmd_plan_score,
    "paper": cmd_paper, "daily": cmd_daily,
    "log-trade": cmd_log_trade, "report": cmd_report,
    "league": cmd_league, "pause": cmd_pause, "resume": cmd_pause,
    "model-fetch": cmd_model_fetch, "fundamentals-fetch": cmd_fundamentals_fetch,
    "model-score": cmd_model_score, "model-test": cmd_model_test,
    "kronos-score": cmd_kronos_score, "kronos-test": cmd_kronos_test,
    "alerts": cmd_alerts, "alert-test": cmd_alert_test, "dashboard": cmd_dashboard,
}

if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        # News text can hold characters a Windows console can't print; show "?" rather than crash.
        # Under pythonw (the scheduled task, no window) there is no console: stream is None.
        if stream is not None:
            stream.reconfigure(errors="replace")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args()
    if args.cmd == "daily":
        run_daily_guarded(args)
    else:
        COMMANDS[args.cmd](load_config(), args)
