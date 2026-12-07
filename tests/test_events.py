"""Earnings releases read by the LLM: finding them, reading them, checking the answer, and scoring it."""
import json
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tradebot import db, events
from tradebot.llm import LLMError, LLMReply

RELEASE = """ACME Corp Reports Third Quarter Results
Revenue rose 12% to $4.2 billion, compared with $3.75 billion a year ago.
Net income was $610 million, up from $480 million.
The company raised its full-year revenue outlook to $16.5 billion.
"We saw strong demand across every region," said the Chief Executive.
""" + "Forward-looking statements are subject to risks. " * 10


def answer(**changes):
    base = {"revenue": "up", "earnings": "up", "guidance": "raised", "stance": "bullish", "confidence": 0.7,
            "summary": "Revenue rose 12% and the outlook was raised.",
            "reasoning": "Demand is strong and guidance went up to $16.5 billion.",
            "quotes": ["raised its full-year revenue outlook"], "risks": ["Costs could rise."]}
    return {**base, **changes}


# ---------------------------------------------------------------- finding releases

def submissions(*rows):
    keys = ["accessionNumber", "form", "items", "acceptanceDateTime", "primaryDocument"]
    return {"name": "ACME CORP", "filings": {"recent": {k: [r[i] for r in rows] for i, k in enumerate(keys)}}}


def test_only_original_8ks_with_the_item_from_the_start_date_on_are_kept():
    doc = submissions(
        ("0001-26-000001", "8-K", "2.02,9.01", "2026-12-08T21:05:00.000Z", "a.htm"),   # kept
        ("0001-26-000002", "8-K/A", "2.02", "2026-12-08T22:00:00.000Z", "b.htm"),      # an amendment
        ("0001-26-000003", "8-K", "5.02", "2026-12-08T21:00:00.000Z", "c.htm"),        # another item
        ("0001-26-000004", "10-Q", "", "2026-12-08T21:00:00.000Z", "d.htm"),
        ("0001-26-000005", "8-K", "2.02", "2026-12-07T03:00:00.000Z", "e.htm"))        # Dec 6, 10 pm New York
    found = events.earnings_filings(doc, "2026-12-07", ["2.02"])
    assert [f["accession"] for f in found] == ["0001-26-000001"]
    assert found[0]["accepted"] == "2026-12-08T21:05:00+00:00"


def test_each_stock_is_watched_under_the_sec_number_that_files_for_it_today():
    links = {"GOOGL": [(1288776, None, "2015-10-02"), (1652044, "2015-10-02", None)], "ACME": [(5, None, None)],
             "GONE": [(7, None, None)]}
    firms = events.companies(links, {"GOOGL": "GOOGL", "ACME": "ACM"}, "2026-12-07")
    assert firms == {1652044: ("GOOGL", "GOOGL"), 5: ("ACME", "ACM")}


class FakeSec:
    """SEC answers from a dict of URL -> text (or an exception to raise)."""
    def __init__(self, pages):
        self.pages, self.asked = pages, []

    def get(self, url):
        self.asked.append(url)
        page = self.pages.get(url)
        if isinstance(page, Exception):
            raise page
        if page is None:
            return None
        return SimpleNamespace(text=page, json=lambda: json.loads(page))


def test_new_releases_are_stored_once(tmp_path):
    conn = events.connect(str(tmp_path / "e.db"))
    doc = submissions(("0001-26-000001", "8-K", "2.02", "2026-12-08T21:05:00.000Z", "a.htm"))
    sec = FakeSec({events.SUBMISSIONS_URL.format(cik=5): json.dumps(doc)})
    assert events.find_new(conn, sec, {5: ("ACME", "ACM")}, "2026-12-07", ["2.02"], say=lambda _: None) == 1
    assert events.find_new(conn, sec, {5: ("ACME", "ACM")}, "2026-12-07", ["2.02"], say=lambda _: None) == 0
    row = conn.execute("SELECT symbol, ticker, company FROM filings").fetchone()
    assert row == ("ACME", "ACM", "ACME CORP")


def test_the_press_release_exhibit_is_read_rather_than_the_cover_page():
    index = """<table class="tableFile"><tr><th>Seq</th></tr>
      <tr><td>1</td><td>8-K</td><td><a href="/ix?doc=/Archives/edgar/data/5/1/acme-8k.htm">acme-8k.htm</a></td><td>8-K</td></tr>
      <tr><td>2</td><td>Press release</td><td><a href="/Archives/edgar/data/5/1/ex99-2.htm">x</a></td><td>EX-99.2</td></tr>
      <tr><td>3</td><td>Press release</td><td><a href="/Archives/edgar/data/5/1/ex99-1.htm">x</a></td><td>EX-99.1</td></tr>
    </table>"""
    base = "https://www.sec.gov/Archives/edgar/data/5/1/"
    assert events.release_url(index, base, "acme-8k.htm") == base + "ex99-1.htm"
    assert events.release_url("<table class='tableFile'></table>", base, "acme-8k.htm") == base + "acme-8k.htm"


def test_html_becomes_readable_lines():
    html = ("<html><style>p{}</style><p>Revenue&nbsp;rose 12%</p><table><tr><td>Q3</td><td>$4.2</td></tr>"
            "</table></html>")
    assert events.html_text(html) == "Revenue rose 12%\nQ3\n$4.2"


# ---------------------------------------------------------------- checking the answer

def test_a_well_grounded_answer_passes():
    assert events.verify(events.Reading(**answer()), RELEASE) == []


def test_quotes_and_figures_must_come_from_the_release():
    made_up = events.Reading(**answer(quotes=["record profits in every segment"]))
    assert "not in the release" in events.verify(made_up, RELEASE)[0]
    number = events.Reading(**answer(summary="Revenue rose 15% to $4.2 billion."))
    assert any("15%" in p for p in events.verify(number, RELEASE))
    curly = events.Reading(**answer(quotes=["“We saw strong demand across every region,”"]))
    assert events.verify(curly, RELEASE) == []                        # typographic quotes still match


def test_a_view_needs_a_quote_but_neutral_does_not():
    assert "quote the release" in events.verify(events.Reading(**answer(quotes=[])), RELEASE)[0]
    assert events.verify(events.Reading(**answer(stance="neutral", quotes=[])), RELEASE) == []


# ---------------------------------------------------------------- the daily read

class FakeLLM:
    model = "fake-model"

    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def generate_json(self, prompt, schema):
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMReply(json.dumps(reply), 100, 50, "fake-model")


def stored(tmp_path, accessions, accepted="2026-12-08T21:05:00+00:00"):
    conn = events.connect(str(tmp_path / "e.db"))
    pages = {}
    for acc in accessions:
        conn.execute("INSERT INTO filings VALUES (?,?,?,?,?,?,?,?,?,?)",
                     (acc, 5, "ACME", "ACM", "ACME CORP", "8-K", "2.02", accepted, "a.htm", "now"))
        base = events.ARCHIVE.format(cik=5, folder=acc.replace("-", ""))
        pages[base + f"{acc}-index.htm"] = "<table class='tableFile'></table>"
        pages[base + "a.htm"] = f"<p>{RELEASE}</p>"
    conn.commit()
    return conn, FakeSec(pages)


NOW = datetime(2026, 12, 8, 22, 30, tzinfo=timezone.utc)


def test_reading_keeps_good_answers_rejects_bad_ones_and_stops_at_the_budget(tmp_path):
    accs = ["0001-26-00000%d" % i for i in range(1, 4)]
    conn, sec = stored(tmp_path, accs)
    llm = FakeLLM([answer(), answer(summary="Revenue rose 99%.")])
    told = []
    result = events.read_waiting(conn, sec, llm, budget=2, max_age_days=4, max_chars=10_000,
                                 say=lambda _: None, now=NOW, on_note=told.append)
    assert (result.read, result.kept, result.rejected) == (2, 1, 1)
    statuses = dict(conn.execute("SELECT accession, status FROM notes"))
    assert sorted(statuses.values()) == ["ok", "rejected"]
    order = sorted(accs, key=events.read_order)
    assert set(statuses) == set(order[:2])                            # read in the fixed hash order
    assert told[0]["ticker"] == "ACM" and told[0]["stance"] == "bullish"
    assert "Revenue rose 12%" in llm.prompts[0] and "ACME CORP (ticker ACM)" in llm.prompts[0]
    assert "2026-12-08 16:05" in llm.prompts[0]                       # acceptance shown in New York time


def test_old_releases_are_skipped_and_failures_wait_for_the_next_run(tmp_path):
    conn, sec = stored(tmp_path, ["0001-26-000001"], accepted="2026-12-01T21:05:00+00:00")
    result = events.read_waiting(conn, sec, FakeLLM([]), 5, 4, 10_000, say=lambda _: None, now=NOW)
    assert result.skipped == 1 and conn.execute("SELECT status FROM notes").fetchone()[0] == "skipped"

    (tmp_path / "b").mkdir()
    conn, sec = stored(tmp_path / "b", ["0001-26-000002"])
    result = events.read_waiting(conn, sec, FakeLLM([LLMError("no model could answer")]), 5, 4, 10_000,
                                 say=lambda _: None, now=NOW)
    assert result.failed == 1 and "model service failed" in result.stopped
    assert len(events.waiting(conn)) == 1                             # an error is tried again next time


def test_sec_refusing_the_download_explains_the_user_agent(tmp_path):
    from tradebot.fundamentals import SecError
    conn, sec = stored(tmp_path, ["0001-26-000001"])
    sec.pages = {url: SecError(403, url) for url in sec.pages}
    result = events.read_waiting(conn, sec, FakeLLM([]), 5, 4, 10_000, say=lambda _: None, now=NOW)
    assert "SEC_USER_AGENT" in result.stopped


# ---------------------------------------------------------------- scoring

def prices_db(path, symbol, opens, closes, days):
    conn = db.connect(str(path))
    db.init_db(conn)
    db.upsert_prices(conn, pd.DataFrame({"symbol": symbol, "date": days, "open": opens, "high": closes,
                                         "low": opens, "close": closes, "volume": 1.0}))
    return conn


def test_a_note_is_scored_from_the_first_open_after_it_was_written(tmp_path):
    days = [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2026-12-07", periods=8)]
    stock = prices_db(tmp_path / "m.db", "ACME", [10, 10, 11, 11, 12, 12, 13, 13], [10] * 8, days)
    spy = prices_db(tmp_path / "b.db", "SPY", [100.0] * 8, [100.0] * 8, days)
    conn = events.connect(str(tmp_path / "e.db"))
    conn.execute("INSERT INTO filings VALUES (?,?,?,?,?,?,?,?,?,?)",          # after Tuesday's close
                 ("acc", 5, "ACME", "ACM", "ACME", "8-K", "2.02", "2026-12-08T21:05:00+00:00", "a.htm", "x"))
    events.save_note(conn, "acc", "ok", stance="bullish", confidence=0.6, guidance="raised", summary="s")
    conn.execute("UPDATE notes SET ts = '2026-12-08T22:30:00+00:00'")
    notes = events.scored_notes(conn, stock, spy, [2], "SPY")
    row = notes.iloc[0]
    assert row["entry"] == "2026-12-09"                                       # Wednesday's open
    assert row["excess_2"] == pytest.approx(12 / 11 - 1)                      # Wed open 11 -> Fri open 12
    assert row["reaction"] == pytest.approx(11 / 10 - 1)                      # Tue close 10 -> Wed open 11
    assert events.audit(conn, notes, "2026-12-07")["passed"]


def test_the_audit_catches_a_note_dated_before_its_filing(tmp_path):
    conn = events.connect(str(tmp_path / "e.db"))
    conn.execute("INSERT INTO filings VALUES (?,?,?,?,?,?,?,?,?,?)",
                 ("acc", 5, "ACME", "ACM", "ACME", "8-K", "2.02", "2026-12-08T21:05:00+00:00", "a.htm", "x"))
    events.save_note(conn, "acc", "ok", stance="bullish")
    conn.execute("UPDATE notes SET ts = '2026-12-08T20:00:00+00:00'")
    check = events.audit(conn, pd.DataFrame(columns=["entry", "ts"]), "2026-12-07")
    assert check["early_notes"] == 1 and not check["passed"]


def test_the_grouped_t_statistic_counts_weeks_not_notes():
    rng = np.random.default_rng(0)
    x = np.tile([1.0, -1.0], 200)
    week_effect = np.repeat(rng.normal(0, 0.05, 20), 20)
    y = 0.002 * x + week_effect + rng.normal(0, 0.01, 400)
    slope, t = events.clustered_slope(y, x, np.repeat(np.arange(20), 20))
    assert slope == pytest.approx(0.002, abs=0.002) and np.isfinite(t)
    # The same notes treated as all in one week cannot give a t-statistic at all.
    assert np.isnan(events.clustered_slope(y, x, np.zeros(400))[1])


def notes_frame(n, gap, noise=0.02, seed=1):
    rng = np.random.default_rng(seed)
    stance = np.where(np.arange(n) % 2 == 0, "bullish", "bearish")
    excess = np.where(stance == "bullish", gap / 2, -gap / 2) + rng.normal(0, noise, n)
    entry = pd.bdate_range("2027-01-04", periods=n // 5 + 1).repeat(5)[:n].strftime("%Y-%m-%d")
    return pd.DataFrame({"stance": stance, "excess_20": excess, "entry": entry})


TEST = {"horizon": 20, "min_events": 300, "min_t": 2.0, "cost_bps": 5}


def test_the_pass_mark_needs_enough_notes_a_large_t_and_a_gap_above_costs():
    assert events.pass_mark(notes_frame(100, 0.05), TEST)["verdict"].startswith("not enough notes")
    strong = events.pass_mark(notes_frame(400, 0.03), TEST)
    assert strong["passed"] and strong["t"] > 2
    weak = events.pass_mark(notes_frame(400, 0.0), TEST)
    assert weak["verdict"].startswith("FAIL") and not weak["passed"]
    tiny = events.pass_mark(notes_frame(400, 0.0015, noise=0.0001), TEST)     # real but below 0.20% of costs
    assert tiny["t"] > 2 and not tiny["passed"]


def test_the_report_renders_with_no_notes_yet():
    empty = pd.DataFrame(columns=["stance", "excess_5", "excess_20", "excess_60", "reaction", "guidance",
                                  "entry", "accepted", "ticker", "confidence", "summary"])
    found = {"items": ["2.02"], "start": "2026-12-07", "companies": 396, "filings": 0, "statuses": {}}
    text = events.render(found, empty, TEST, [5, 20, 60], {"early_notes": 0, "early_entries": 0,
                                                          "before_start": 0, "passed": True})
    assert "no scored notes yet" in text and "Result: PASS" in text


def test_the_dashboard_lists_kept_notes_newest_first(tmp_path):
    from tradebot import dashboard_data as dd
    assert dd.event_notes(tmp_path / "none.db").empty
    conn = events.connect(str(tmp_path / "e.db"))
    for acc, when, status in (("a", "2026-12-08T21:05:00+00:00", "ok"), ("b", "2026-12-09T12:00:00+00:00", "ok"),
                              ("c", "2026-12-09T13:00:00+00:00", "rejected")):
        conn.execute("INSERT INTO filings VALUES (?,?,?,?,?,?,?,?,?,?)",
                     (acc, 5, "ACME", acc.upper(), "ACME", "8-K", "2.02", when, "a.htm", "x"))
        events.save_note(conn, acc, status, stance="bullish", confidence=0.5, summary=acc)
    conn.close()
    table = dd.event_notes(tmp_path / "e.db")
    assert table["ticker"].tolist() == ["B", "A"]
    assert str(table["filed"].iloc[0]) == "2026-12-09 07:00:00"                # New York time
