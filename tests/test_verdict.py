"""Verdicts on one stock: SEC warnings, what each signal says and has proven, the fixed rules, and scoring."""
import argparse
import json
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import main
from tradebot import db, fundamentals, verdict
from tradebot.verdict import Signal, Warning

TODAY = "2026-12-07"


def filings(*rows):
    """A data.sec.gov submissions file: rows of (filing date, accepted, form, items)."""
    keys = ["filingDate", "acceptanceDateTime", "form", "items"]
    return {"name": "ACME CORP", "filings": {"recent": {k: [r[i] for r in rows] for i, k in enumerate(keys)}}}


# ---------------------------------------------------------------- SEC warnings

def test_a_late_report_notice_is_serious_until_the_report_is_filed():
    late = ("2026-12-04", "2026-12-04T21:00:00.000Z", "NT 10-Q", "")
    open_ = verdict.warnings(filings(late), TODAY, 90)
    assert [(w.form, w.serious, w.resolved) for w in open_] == [("NT 10-Q", True, None)]
    assert open_[0].wait_for == "the late quarterly report is filed"
    filed = ("2026-12-06", "2026-12-06T13:00:00.000Z", "10-Q", "")
    done = verdict.warnings(filings(filed, late), TODAY, 90)
    assert done[0].resolved == "the late report was filed on 2026-12-06" and done[0].wait_for is None
    assert verdict.red_flags(filings(late), TODAY, 90) and not verdict.red_flags(filings(filed, late), TODAY, 90)


def test_8k_items_are_sorted_into_serious_and_notable_and_old_ones_are_left_out():
    doc = filings(("2026-12-01", "2026-12-01T21:00:00.000Z", "8-K", "2.02,5.02,9.01"),
                  ("2026-11-20", "2026-11-20T21:00:00.000Z", "8-K", "4.02"),
                  ("2026-11-25", "2026-11-25T21:00:00.000Z", "144", ""),
                  ("2026-11-26", "2026-11-26T21:00:00.000Z", "144", ""),
                  ("2026-06-01", "2026-06-01T21:00:00.000Z", "NT 10-K", ""))     # more than 90 days ago
    found = verdict.warnings(doc, TODAY, 90)
    assert [w.form for w in found] == ["8-K item 4.02", "8-K item 5.02", "Form 144"]   # serious first, then newest
    assert found[0].serious and not found[0].resolved
    assert found[2].what.startswith("2 notice(s)") and found[2].date == "2026-11-26"
    amended = filings(("2026-12-03", "2026-12-03T12:00:00.000Z", "10-K/A", ""),
                      ("2026-11-20", "2026-11-20T21:00:00.000Z", "8-K", "4.02"))
    assert verdict.warnings(amended, TODAY, 90)[0].resolved == "amended reports were filed on 2026-12-03"
    assert verdict.warnings(None, TODAY, 90) == []
    assert verdict.last_earnings(doc) == "2026-12-01" and verdict.last_earnings(None) is None


# ---------------------------------------------------------------- signals

REPORT = """| Model | Days | Rank IC | t | Top beats rest | Top return | Top after costs | t | Weeks |
|---|---|---|---|---|---|---|---|---|
| ridge | 1987 | +0.0110 | +1.27 | 51% | +2.0% | +0.5% | +0.15 | 55% |
| gbm | 1987 | +0.0300 | +2.50 | 53% | +8.1% | +5.1% | +2.10 | 60% |
"""


def test_the_model_record_is_read_from_the_test_report():
    assert verdict.model_record(REPORT, "gbm") == (0.03, 2.5, 2.1)
    assert verdict.model_record(REPORT, "ridge") == (0.011, 1.27, 0.15)
    assert verdict.model_record(REPORT, "gbm-fund") is None and verdict.model_record("", "gbm") is None


@pytest.fixture
def mconn(tmp_path):
    conn = db.connect(str(tmp_path / "m.db"))
    db.init_db(conn)
    rows = [(s, "2026-12-04", 1.0, 1.0, 1.0, 1.0, 1.0) for s in ("ACME", "B", "C")]
    db.upsert_prices(conn, pd.DataFrame(rows, columns=["symbol", "date", "open", "high", "low", "close", "volume"]))
    conn.executemany("INSERT INTO model_scores VALUES (?,?,?,?)",
                     [(m, "2026-12-04", s, v) for m in ("ridge", "gbm")
                      for s, v in (("ACME", 3.0), ("B", 2.0), ("C", 1.0))])
    conn.commit()
    return conn


def test_each_model_says_where_it_ranks_the_stock_and_whether_its_test_passed(mconn):
    out = verdict.model_signals(mconn, ["ridge", "gbm", "gbm-fund"], "ACME", 1, REPORT, 2.0)
    ridge, gbm, fund = out
    assert ridge.lean == 1 and not ridge.proven and "#1 of 3" in ridge.says
    assert gbm.proven and "proven: ranking skill t = +2.50" in gbm.record
    assert not fund.available and "no test report yet" in fund.record
    assert verdict.model_signals(mconn, ["gbm"], "C", 1, REPORT, 2.0)[0].lean == -1      # the bottom group
    assert not verdict.model_signals(mconn, ["gbm"], None, 1, REPORT, 2.0)[0].available   # not in the universe


def test_the_trend_rule_needs_enough_history():
    up = pd.Series(np.linspace(10, 20, 260), index=pd.bdate_range("2026-01-01", periods=260))
    assert verdict.trend_signal(up, {"fast": 50, "slow": 200}).lean == 1
    assert verdict.trend_signal(up[::-1].set_axis(up.index), {"fast": 50, "slow": 200}).lean == -1
    assert not verdict.trend_signal(up.tail(100), {"fast": 50, "slow": 200}).available


# ---------------------------------------------------------------- the rules

def sig(name, lean, proven=False, available=True):
    return Signal(name, "", lean, proven, "", available)


def test_an_open_serious_warning_means_hold_off_whatever_the_signals_say():
    warn = [Warning("2026-12-04", "NT 10-Q", "a late notice", True, None, "the report is filed")]
    choice, reason = verdict.decide([sig("gbm ranking model", 1, proven=True)], warn, "ACME")
    assert choice == "hold off" and "Wait until the report is filed" in reason
    resolved = [Warning("2026-12-04", "NT 10-Q", "a late notice", True, "filed", None)]
    assert verdict.decide([sig("gbm ranking model", 1, proven=True)], resolved, "ACME")[0] == "buy"


def test_only_proven_signals_decide():
    unproven = [sig("trend rule", 1), sig("Gemini research note", 1)]
    assert verdict.decide(unproven, [], "ACME")[0] == "no clear answer"
    assert verdict.decide(unproven + [sig("Gemini earnings-release note", -1, True)], [], "ACME")[0] == "avoid"
    both = [sig("Gemini earnings-release note", -1, True), sig("gbm ranking model", 1, True)]
    assert verdict.decide(both, [], "ACME")[0] == "no clear answer"
    off = [sig("Gemini earnings-release note", 1, True, available=False)]
    assert verdict.decide(off, [], "ACME")[0] == "no clear answer"                   # no note: no vote


def test_the_ranking_models_cast_one_vote_between_them():
    signals = [sig("ridge ranking model", 1), sig("gbm ranking model", 1), sig("gbm-fund ranking model", 0),
               sig("trend rule", -1), sig("Gemini research note", -1)]
    assert [v[1] for v in verdict.votes(signals)] == [1, -1, -1]
    v = verdict.Verdict("ACM", "ACME", TODAY, "no clear answer", "", signals)
    assert v.lean == -1 and v.proven_lean == 0


def test_the_verdict_reads_as_plain_text():
    v = verdict.Verdict("ACM", "ACME CORP", TODAY, "hold off", "Wait.",
                        [sig("gbm ranking model", 1)], [Warning("2026-12-04", "NT 10-Q", "a late notice", True)],
                        {"flag_days": 90, "price": {"last close": "$1.00"}, "paper": "does not hold it."},
                        ["prices are old."], ["the late report is filed"], "4% at most.")
    text = verdict.render(v)
    for part in ("VERDICT: HOLD OFF", "NT 10-Q: a late notice [SERIOUS, not resolved]", "last close: $1.00",
                 "The paper bot: does not hold it.", "Sizing, if you buy", "  - the late report is filed",
                 "Note: prices are old.", "none of which has yet"):
        assert part in text
    unchecked = verdict.Verdict("ACM", "ACM", TODAY, "no clear answer", "", facts={"sec": "not checked",
                                                                                     "sec_why": "Not checked: x."})
    assert "Not checked: x." in verdict.render(unchecked)


# ---------------------------------------------------------------- scoring

def test_a_verdict_is_scored_from_the_first_close_it_could_trade_at():
    assert verdict.scored_from("2026-12-07T15:00:00+00:00", "2026-12-04") == "2026-12-06"   # 10 am: that day's close
    assert verdict.scored_from("2026-12-08T01:00:00+00:00", "2026-12-04") == "2026-12-07"   # 8 pm: the next one
    assert verdict.scored_from("2026-12-07T15:00:00+00:00", "2026-12-07") == "2026-12-07"   # never before its prices


def test_verdicts_are_scored_against_the_benchmark(tmp_path):
    conn = db.connect(str(tmp_path / "t.db"))
    db.init_db(conn)
    days = pd.bdate_range("2026-11-30", periods=10)
    stock = pd.Series(np.arange(100.0, 110.0), index=days)
    spy = pd.Series(100.0, index=days)
    for ts, verdict_, lean in (("2026-12-01T22:00:00+00:00", "hold off", -1),     # 5 pm: from Dec 2's close
                               ("2026-12-01T23:00:00+00:00", "buy", 1)):          # same prices: the first one counts
        conn.execute("INSERT INTO verdicts (ts, symbol, as_of, verdict, lean, proven_lean, text) "
                     "VALUES (?, 'ACM', '2026-12-01', ?, ?, 0, '')", (ts, verdict_, lean))
    table = verdict.score(conn, lambda s: stock, spy, [5])
    hold = table[table["group"] == "hold off"].iloc[0]
    assert hold["verdicts"] == 1 and hold["vs_SPY_5"] == pytest.approx(107 / 102 - 1)
    assert set(table["group"]) == {"hold off", "unproven lean: avoid"}


# ---------------------------------------------------------------- the command

class FakeSec:
    def __init__(self, pages):
        self.pages, self.asked = pages, []

    def get(self, url):
        self.asked.append(url)
        if url not in self.pages:
            return None
        return SimpleNamespace(json=lambda: self.pages[url])


@pytest.fixture
def setup(tmp_path, monkeypatch, mconn):
    """A main database with 260 rising closes for ACM (2015 ticker ACME), a model database, files."""
    conn = db.connect(str(tmp_path / "t.db"))
    db.init_db(conn)
    days = pd.bdate_range(end=pd.Timestamp(TODAY), periods=260).strftime("%Y-%m-%d")
    for sym in ("ACM", "SPY", "OTH"):
        db.upsert_prices(conn, pd.DataFrame({"symbol": sym, "date": days, "open": 1.0, "high": 1.0, "low": 1.0,
                                             "close": np.linspace(10, 20, len(days)), "volume": 1.0}))
    (tmp_path / "tickers.csv").write_text("symbol,today\nACME,ACM\nOLD,OTH\n", encoding="utf-8")
    (tmp_path / "ciks.csv").write_text("symbol,cik\nACME,5\n", encoding="utf-8")
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "model_test_report.md").write_text(REPORT, encoding="utf-8")
    cfg = {"db_path": str(tmp_path / "t.db"), "benchmark": "SPY", "start_date": "2016-01-01", "strategies": {},
           "verdict": {"flag_days": 90, "research_max_age_days": 5, "earnings_note_max_age_days": 100,
                       "min_t": 2.0, "horizons": [5, 20]},
           "model": {"prices_path": str(tmp_path / "m.db"), "models": {"ridge": {}, "gbm": {}}, "top_n": 1},
           "paper_bot": {"tickers": str(tmp_path / "tickers.csv")},
           "fundamentals": {"ciks": str(tmp_path / "ciks.csv")}, "events": {}}
    today = date.today()
    late = filings(((today - timedelta(days=2)).isoformat(), "2026-12-04T21:00:00.000Z", "NT 10-Q", ""))
    pages = {"https://data.sec.gov/submissions/CIK0000000005.json": late,
             "https://data.sec.gov/submissions/CIK0000000009.json": filings(),
             "https://www.sec.gov/files/company_tickers.json": {"0": {"cik_str": 9, "ticker": "OTH"}}}
    sec = FakeSec(pages)
    monkeypatch.setattr(fundamentals, "Sec", lambda agent: sec)
    secrets = {"sec_user_agent": "Jane Doe jane@example.com", "gemini_key": None,
               "alpaca_key": "k", "alpaca_secret": "s"}
    monkeypatch.setattr(main, "load_secrets", lambda: secrets)
    monkeypatch.setattr(main, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(main, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(main, "ROOT", tmp_path)
    return SimpleNamespace(cfg=cfg, conn=conn, sec=sec, secrets=secrets, tmp=tmp_path)


def run(setup, *symbols):
    main.cmd_verdict(setup.cfg, argparse.Namespace(symbols=list(symbols), no_llm=True, offline=True))
    return (setup.tmp / "logs" / "verdict.log").read_text(encoding="utf-8")


def test_a_late_filing_notice_makes_the_verdict_hold_off_and_it_is_stored(setup):
    text = run(setup, "acm")
    assert "ACM (ACME CORP)" in text and "VERDICT: HOLD OFF" in text
    assert "gbm ranking model: buy: #1 of 3" in text and "proven: ranking skill t = +2.50" in text
    assert "the late quarterly report is filed (NT 10-Q" in text
    row = setup.conn.execute("SELECT symbol, verdict, warnings FROM verdicts").fetchone()
    assert row[:2] == ("ACM", "hold off") and json.loads(row[2])[0]["form"] == "NT 10-Q"


def test_a_stock_outside_the_2015_list_is_looked_up_in_secs_ticker_list(setup):
    text = run(setup, "OTH")
    assert "https://www.sec.gov/files/company_tickers.json" in setup.sec.asked
    assert "VERDICT: NO CLEAR ANSWER" in text and "none found" in text


def test_without_an_email_the_sec_check_is_skipped_and_said_so(setup):
    setup.secrets["sec_user_agent"] = None
    text = run(setup, "OTH")
    assert "Not checked: its SEC number is not on file here" in text
    assert "VERDICT: NO CLEAR ANSWER" in text


def test_an_old_ticker_is_followed_to_todays_and_an_unknown_one_is_reported(setup):
    text = run(setup, "OLD", "ZZZZ")
    assert "OLD now trades as OTH" in text
    assert "ZZZZ: no prices" in text


def test_the_events_step_alerts_once_on_a_held_stocks_new_warning(setup):
    lines = []
    check = main._red_flag_check(setup.cfg, setup.conn, {"ACM"}, lines.append)
    filed = date.today().isoformat()
    late = filings((filed, f"{filed}T21:00:00.000Z", "NT 10-Q", ""))
    check("ACM", late)
    check("ACM", late)                                   # the next day's run: already told
    check("XYZ", late)                                   # not held: no alert
    titles = [t for (t,) in setup.conn.execute("SELECT title FROM alerts")]
    assert titles == [f"SEC warning on ACM: NT 10-Q filed {filed}"] and len(lines) == 1


def test_the_real_config_has_the_verdict_settings():
    from tradebot.config import load_config
    vc = load_config()["verdict"]
    assert vc["flag_days"] == 90 and vc["min_t"] == 2.0
