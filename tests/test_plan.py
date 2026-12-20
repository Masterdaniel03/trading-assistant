"""Trade plans: estimates from past picks, trading days, holdings, the fixed rules, storing and scoring."""
import argparse
from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

import main
from tradebot import db
from tradebot import plan as tp
from tradebot.config import load_config

NY = ZoneInfo("America/New_York")
SETTINGS = tp.Settings("gbm", "rank-gbm-sized", top_n=2, horizon=5, stop_pct=0.375, cap=0.04, limit_sigmas=1.0)


def flat_cal(**buckets):
    """A calibration whose groups have the given (low, mid, high) moves."""
    cal = tp.Calibration(5, "2019-01-02", "2026-12-10")
    for name, (low, mid, high) in buckets.items():
        cal.buckets[name] = {"cases": 100, "low": low, "mid": mid, "high": high, "up": 0.55}
    return cal


CAL = flat_cal(top=(-1.0, 0.1, 1.0), **{str(k): (-1.0, 0.0, 1.0) for k in range(1, 6)})


# ---------------------------------------------------------------- estimates from past picks

def test_buckets_are_the_top_n_then_fifths_of_the_list():
    assert tp.bucket_of(2, 100, 2) == "top"
    assert tp.bucket_of(3, 100, 2) == "1" and tp.bucket_of(20, 100, 2) == "1"
    assert tp.bucket_of(21, 100, 2) == "2" and tp.bucket_of(100, 100, 2) == "5"


def panel(days=120, stocks=30, seed=1):
    rng = np.random.default_rng(seed)
    index = pd.bdate_range("2026-01-01", periods=days)
    cols = [f"S{i:02d}" for i in range(stocks)]
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.02, (days, stocks)), axis=0)), index, cols)
    opens = close.shift(1).fillna(close) * (1 + rng.normal(0, 0.002, close.shape))
    return opens, close


def test_estimates_come_from_known_outcomes_only_and_follow_the_ranks():
    opens, close = panel()
    z, _ = tp.moves(opens, close, 5, 20)
    cheat = z.copy()                                 # scores that know the outcome: the top group must do best
    cal = tp.calibrate(cheat.where(z.notna(), 0.0), opens, close, 5, 3, 20, (0.1, 0.9))
    assert cal.buckets["top"]["mid"] > cal.buckets["1"]["mid"] > cal.buckets["5"]["mid"]
    assert cal.buckets["top"]["up"] > 0.9 and cal.buckets["5"]["up"] < 0.1
    # The last 6 days' outcomes (sale at the open 6 days later) are not known yet, and are not used.
    assert cal.last == close.index[-7].strftime("%Y-%m-%d")
    assert cal.first == close.index[20].strftime("%Y-%m-%d")     # 20 returns for the typical move
    assert sum(b["cases"] for b in cal.buckets.values()) == int(np.isfinite(z.to_numpy()).sum())


def test_an_estimate_scales_the_groups_moves_by_the_stocks_own_typical_move():
    est = CAL.estimate("top", 100.0, 0.02)
    scale = 0.02 * np.sqrt(5)
    assert est["mid"] == pytest.approx(100 * (1 + 0.1 * scale))
    assert est["low"] == pytest.approx(100 * (1 - scale)) and est["high"] == pytest.approx(100 * (1 + scale))
    assert CAL.estimate("top", 100.0, float("nan")) is None and CAL.estimate("top", 100.0, 0.0) is None
    assert flat_cal(top=(-500.0, 0, 1)).estimate("top", 10.0, 0.1)["low"] == 0.0     # never below zero


# ---------------------------------------------------------------- trading days

SESSIONS = ["2026-12-17", "2026-12-18", "2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24",
            "2026-12-28", "2026-12-29", "2026-12-30"]


def test_the_plan_is_acted_on_at_the_first_open_still_ahead():
    assert tp.entry_session(SESSIONS, "2026-12-18", datetime(2026, 12, 20, 10, tzinfo=NY)) == "2026-12-21"
    assert tp.entry_session(SESSIONS, "2026-12-18", datetime(2026, 12, 21, 8, tzinfo=NY)) == "2026-12-21"
    assert tp.entry_session(SESSIONS, "2026-12-18", datetime(2026, 12, 21, 10, tzinfo=NY)) == "2026-12-22"
    assert tp.entry_session(SESSIONS, "2026-12-18", datetime(2027, 1, 5, 10, tzinfo=NY)) is None


def test_the_recheck_counts_trading_days_so_holidays_are_skipped():
    assert tp.session_after(SESSIONS, "2026-12-21", 4) == "2026-12-28"      # Christmas is not a session
    assert tp.session_after(SESSIONS, "2026-12-21", 5) == "2026-12-29"
    assert tp.session_after(SESSIONS, "2026-12-29", 5) is None and tp.session_after(SESSIONS, None, 1) is None
    assert tp.weekdays("2026-12-18", 3) == ["2026-12-21", "2026-12-22", "2026-12-23"]


# ---------------------------------------------------------------- your holdings

def test_holdings_are_shares_at_average_cost_and_a_full_sale_closes_them(tmp_path):
    conn = db.connect(str(tmp_path / "t.db"))
    db.init_db(conn)
    for side, sym, qty, price in [("buy", "nvda", 10, 129.0), ("buy", "NVDA", 30, 125.25), ("buy", "NVDA", 10, 129.99),
                                  ("buy", "AAPL", 5, 200.0), ("sell", "AAPL", 5, 210.0), ("sell", "NVDA", 10, 140.0)]:
        db.log_trade(conn, "fidelity_manual", sym, side, qty=qty, price=price, notional=qty * price)
    db.log_trade(conn, "alpaca_paper", "MSFT", "buy", qty=1, price=400.0, notional=400.0)
    held = tp.holdings(conn, "fidelity_manual")
    assert [h.ticker for h in held] == ["NVDA"]
    assert held[0].qty == 40 and held[0].avg_cost == pytest.approx(6347.4 / 50)   # a sale keeps the average


# ---------------------------------------------------------------- the rules

def holding(qty=50, cost=126.948):
    return tp.Holding("NVDA", qty, cost, "2026-12-09")


def test_a_holding_outside_the_top_n_is_sold_and_one_inside_is_kept():
    out = tp.make_plan("NVDA", "NVDA", 106, 390, 141.22, 0.03, SETTINGS, CAL, holding())
    assert (out.kind, out.action) == ("sell", "SELL at the next open")
    assert "#106 of 390" in out.why and out.stop == pytest.approx(126.948 * 0.625)
    kept = tp.make_plan("NVDA", "NVDA", 2, 390, 141.22, 0.03, SETTINGS, CAL, holding())
    assert (kept.kind, kept.action) == ("keep", "KEEP until the re-check") and kept.est["mid"] > 141.22


def test_the_stop_loss_sells_a_holding_whatever_its_rank():
    p = tp.make_plan("NVDA", "NVDA", 1, 390, 79.0, 0.03, SETTINGS, CAL, holding())
    assert p.kind == "sell" and "stop-loss price ($79.34" in p.why


def test_an_unscored_holding_has_only_the_stop_loss():
    p = tp.make_plan("ZZZ", None, None, None, 50.0, 0.02, SETTINGS, CAL, holding(10, 40.0))
    assert p.kind == "none" and "does not score it" in p.why and p.est is None


def test_a_holding_above_the_cap_is_trimmed_to_it():
    s = tp.Settings(**{**SETTINGS.__dict__, "account_value": 20000.0})
    p = tp.make_plan("NVDA", "NVDA", 1, 390, 141.22, 0.03, s, CAL, holding())
    assert "35% of your account, over the 4% cap" in p.size and "hold at most 5 shares (sell 45)" in p.size


def test_a_top_stock_is_a_buy_with_a_limit_and_a_stop_unless_it_is_barred():
    p = tp.make_plan("GILD", "GILD", 1, 390, 100.0, 0.02, SETTINGS, CAL)
    assert p.kind == "buy" and p.limit == pytest.approx(102.0) and p.stop == pytest.approx(62.5)
    barred = tp.make_plan("GILD", "GILD", 1, 390, 100.0, 0.02, SETTINGS, CAL, barred="its SEC filings show x")
    assert barred.kind == "look" and barred.why == "its SEC filings show x"
    low = tp.make_plan("XOM", "XOM", 50, 390, 100.0, 0.02, SETTINGS, CAL)
    assert low.kind == "look" and "the rule buys only the top 2" in low.why


def test_a_stock_that_might_disappear_is_not_bought_and_a_held_one_gets_a_warning():
    s = tp.Settings(**{**SETTINGS.__dict__, "min_price": 5.0, "max_fall": 0.8})
    cheap = tp.make_plan("GT", "GT", 1, 390, 2.99, 0.03, s, CAL, high_3y=10.0)
    assert cheap.kind == "look" and "might disappear: its price ($2.99) is under $5" in cheap.why
    fallen = tp.make_plan("ABC", "ABC", 1, 390, 15.0, 0.03, s, CAL, high_3y=100.0)
    assert fallen.kind == "look" and "85% under its highest close of the last 3 years ($100.00)" in fallen.why
    fine = tp.make_plan("ABC", "ABC", 1, 390, 25.0, 0.03, s, CAL, high_3y=100.0)
    assert fine.kind == "buy"
    held = tp.make_plan("GT", "GT", 1, 390, 2.99, 0.03, s, CAL, tp.Holding("GT", 10, 2.5, "2026-12-01"), high_3y=10.0)
    assert held.kind == "keep" and "Warning sign of a company in trouble" in held.notes[0]
    assert tp.disappear_risk(2.99, 10.0, SETTINGS) == ""            # rule 5 off: no warning


def test_without_a_position_cap_buys_are_equal_shares_and_holdings_show_their_stop_loss_cost():
    s = tp.Settings(**{**SETTINGS.__dict__, "cap": None, "account_value": 8000.0})
    p = tp.make_plan("NVDA", "NVDA", 106, 390, 141.22, 0.03, s, CAL, holding())
    assert "88% of your $8,000 account (you chose no per-stock limit)" in p.size and "trim" not in p.size
    assert "would cost about $3,093.88, 39% of the account" in p.size
    buy = tp.make_plan("GILD", "GILD", 1, 390, 100.0, 0.02, s, CAL)
    assert tp.buy_amount(s) == 4000.0 and "about $4,000 (50% of your account)" in buy.size   # top_n = 2
    assert tp.buy_amount(tp.Settings(**{**s.__dict__, "cap": 0.04})) == 320.0


def test_a_stock_left_out_is_replaced_by_the_next_best():
    s = tp.Settings(**{**SETTINGS.__dict__, "min_price": 5.0})
    nxt = tp.make_plan("XOM", "XOM", 3, 390, 100.0, 0.02, s, CAL, replaces=True)
    assert nxt.kind == "buy" and "takes the place of a higher stock left out" in nxt.why
    assert tp.make_plan("XOM", "XOM", 3, 390, 100.0, 0.02, s, CAL).kind == "look"


def test_the_model_record_is_read_from_the_test_report():
    report = ("| Model | Days | Rank IC | t | Days positive | Top 25 vs all, before costs /yr | After costs /yr | t | x |\n"
              "|---|---|---|---|---|---|---|---|---|\n| gbm | 1997 | +0.0200 | +1.79 | 54% | +8.0% | +5.3% | +1.04 | 59% |\n")
    assert tp.model_row(report, "gbm") == {"days": 1997, "ic": 0.02, "t_ic": 1.79, "net": "+5.3%", "t_net": 1.04}
    assert tp.model_row(report, "ridge") is None


# ---------------------------------------------------------------- the command

@pytest.fixture
def setup(tmp_path, monkeypatch):
    """A model database of 30 stocks to 2026-12-18 with gbm scores (S00 best), a main database with a
    manual position in S05 and one in ZZZ, which the model doesn't score."""
    opens, close = panel(days=260)
    close.index = opens.index = pd.bdate_range(end="2026-12-18", periods=260)
    mconn = db.connect(str(tmp_path / "m.db"))
    db.init_db(mconn)
    for sym in close:
        db.upsert_prices(mconn, pd.DataFrame({"symbol": sym, "date": close.index.strftime("%Y-%m-%d"),
                                              "open": opens[sym].values, "high": close[sym].values,
                                              "low": close[sym].values, "close": close[sym].values, "volume": 1.0}))
    rows = [("gbm", d.strftime("%Y-%m-%d"), sym, float(30 - i)) for d in close.index[-200:]
            for i, sym in enumerate(close.columns)]
    mconn.executemany("INSERT INTO model_scores VALUES (?,?,?,?)", rows)
    mconn.commit()
    conn = db.connect(str(tmp_path / "t.db"))
    db.init_db(conn)
    days = close.index.strftime("%Y-%m-%d")
    db.upsert_prices(conn, pd.DataFrame({"symbol": "ZZZ", "date": days, "open": 50.0, "high": 50.0, "low": 50.0,
                                         "close": np.linspace(40, 50, len(days)), "volume": 1.0}))
    db.log_trade(conn, "fidelity_manual", "S05", "buy", qty=10, price=90.0, notional=900.0)
    db.log_trade(conn, "fidelity_manual", "ZZZ", "buy", qty=4, price=45.0, notional=180.0)
    (tmp_path / "tickers.csv").write_text("symbol,today\n" + "".join(f"{s},{s}\n" for s in close.columns), encoding="utf-8")
    (tmp_path / "reports").mkdir()
    cfg = {"db_path": str(tmp_path / "t.db"), "benchmark": "SPY", "start_date": "2016-01-01",
           "model": {"prices_path": str(tmp_path / "m.db"), "break_ratio": 3.0},
           "paper_bot": {"follow": "rank-gbm-sized", "tickers": str(tmp_path / "tickers.csv")},
           "verdict": {"min_t": 2.0, "flag_days": 90},
           "plan": {"account": "fidelity_manual", "account_value": None, "entry_limit_sigmas": 1.0,
                    "vol_days": 20, "range": [0.1, 0.9], "sec_check": True}}
    bot = SimpleNamespace(model="gbm", name="rank-gbm-sized", top_n=3, rebalance_days=5,
                          risk={"max_risk_per_position_pct": 0.015, "max_position_pct": 0.04})
    monkeypatch.setattr(main.paper_rank, "followed_bot", lambda cfg, name: bot)
    monkeypatch.setattr(tp, "now_new_york", lambda: datetime(2026, 12, 20, 10, tzinfo=NY))
    monkeypatch.setattr(main, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(main, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(main, "ROOT", tmp_path)
    return SimpleNamespace(cfg=cfg, conn=conn, mconn=mconn, close=close, opens=opens, tmp=tmp_path)


def run_plan(setup, *symbols, account=None):
    main.cmd_plan(setup.cfg, argparse.Namespace(symbols=list(symbols), account=account, offline=True))
    return (setup.tmp / "logs" / "plan.log").read_text(encoding="utf-8")


def test_the_plan_reviews_holdings_and_lists_the_top_n_to_buy(setup):
    text = run_plan(setup)
    assert "TRADE PLAN on prices up to 2026-12-18" in text and "It has NOT passed" not in text   # no report: unknown
    assert "How much to trust it: unknown" in text
    assert "S05: SELL at the next open" in text and "#6 of 30" in text
    assert "ZZZ: NO KEEP-OR-SELL RULE" in text
    assert "BUY LIST for the open on 2026-12-21" in text
    buy_lines = [l.split()[1] for l in text.splitlines() if l.strip()[:2] in ("1 ", "2 ", "3 ")]
    assert buy_lines[:3] == ["S00", "S01", "S02"]
    assert "Re-check after the close on 2026-12-25" in text or "after the close on 2026-12-25" in text
    assert "The dates below count weekdays" in text and "SEC filings were not checked" in text
    kinds = sorted(k for (k,) in setup.conn.execute("SELECT kind FROM plans"))
    assert kinds == ["buy", "buy", "buy", "none", "sell"]
    assert (setup.tmp / "reports" / "trade_plan.md").exists()


def test_a_plan_is_stored_once_per_day_stock_and_action(setup):
    run_plan(setup)
    text = run_plan(setup)
    assert "Stored 0 new plan row(s)" in text
    assert setup.conn.execute("SELECT COUNT(*) FROM plans").fetchone()[0] == 5


def test_asking_about_one_stock_shows_only_it(setup):
    text = run_plan(setup, "s01", account=10000)
    assert "THE STOCKS YOU ASKED ABOUT" in text and "S01: BUY at the next open" in text
    assert "BUY LIST" not in text and "YOUR HOLDINGS" not in text
    assert "about $400 (4% of your account)" in text


def test_plans_are_scored_on_the_opens_they_name(setup):
    run_plan(setup)
    sale = setup.conn.execute("SELECT sell_on FROM plans LIMIT 1").fetchone()[0]
    assert sale == "2026-12-28"
    # Prices after the plan: everything opens 1% up on the buy day and 10% up on the sale day.
    later = pd.bdate_range("2026-12-21", periods=6)
    for sym in setup.close:
        base = setup.close[sym].iloc[-1]
        db.upsert_prices(setup.mconn, pd.DataFrame({"symbol": sym, "date": later.strftime("%Y-%m-%d"),
                                                    "open": [base * 1.01] * 5 + [base * 1.10], "high": base,
                                                    "low": base, "close": base, "volume": 1.0}))
    bench = pd.Series(100.0, index=later)
    opens_for = lambda s: db.load_ohlcv(setup.mconn, [s]).set_index("date")["open"]
    table = tp.score(setup.conn, opens_for, bench).set_index("action")
    assert table.loc["buy", "plans scored"] == 3
    assert table.loc["buy", "earned vs benchmark (average)"] == pytest.approx(1.10 / 1.01 - 1)
    assert table.loc["sell", "plans scored"] == 1


def test_a_buy_that_opens_above_its_limit_counts_as_not_bought(tmp_path):
    conn = db.connect(str(tmp_path / "t.db"))
    db.init_db(conn)
    conn.execute("INSERT INTO plans (ts, as_of, model, ticker, model_symbol, kind, entry, sell_on, limit_price, "
                 "est_low, est_mid, est_high) VALUES ('t', '2026-12-18', 'gbm', 'A', 'A', 'buy', '2026-12-21', "
                 "'2026-12-28', 100, 90, 101, 110)")
    opens = pd.Series([105.0, 108.0], index=pd.to_datetime(["2026-12-21", "2026-12-28"]))
    table = tp.score(conn, lambda s: opens, opens * 0 + 1).set_index("action")
    assert table.loc["buy", "not bought (opened above the limit)"] == 1
    assert np.isnan(table.loc["buy", "earned vs benchmark (average)"])
    assert table.loc["buy", "sale price inside its range"] == 1.0


def test_the_real_config_has_the_plan_settings_and_follows_a_rank_bot():
    cfg = load_config()
    pc = cfg["plan"]
    assert pc["account"] == "fidelity_manual" and pc["range"] == [0.1, 0.9] and pc["vol_days"] == 20
    assert pc["min_price"] == 5.0 and pc["max_fall_3y"] == 0.8      # never buy a stock that might disappear
    bot = main.paper_rank.followed_bot(cfg, cfg["paper_bot"]["follow"])
    assert bot.model and bot.top_n == 25 and bot.rebalance_days == 5
