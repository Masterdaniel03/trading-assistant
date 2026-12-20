"""The unattended daily run, with fake steps. Nothing is fetched or traded."""
from tradebot.daily import DAILY, daily_run, is_last_trading_day_of_week

# Mon 9 .. Fri 13 November 2026, then the next week; Fri 27th is the day after Thanksgiving
WEEK = ["2026-11-09", "2026-11-10", "2026-11-11", "2026-11-12", "2026-11-13", "2026-11-16"]


def recorder(codes=None):
    calls = []

    def run(root, step):
        calls.append(step.args[0])
        return (codes or {}).get(step.args[0], 0), f"output of {step.args[0]}"
    return run, calls


EVERY_DAY = ["fetch", "model-fetch", "fundamentals-fetch", "model-score", "paper", "kronos-score", "research",
             "events", "league", "plan"]


def test_a_normal_weekday_runs_its_steps_in_order_with_the_model_scored_before_trading(tmp_path):
    run, calls = recorder()
    results = daily_run(tmp_path, WEEK, "2026-11-11", run)
    assert calls == EVERY_DAY
    assert all(code == 0 for _, code in results)
    text = (tmp_path / "logs" / "daily_run.log").read_text(encoding="utf-8")
    assert "daily run for 2026-11-11" in text and "output of paper" in text and "all steps ok" in text


def test_the_paper_step_sends_orders():
    assert next(s for s in DAILY if s.args[0] == "paper").args == ["paper", "--execute"]


def test_weekends_and_holidays_do_nothing(tmp_path):
    run, calls = recorder()
    assert daily_run(tmp_path, WEEK, "2026-11-14", run) == []        # Saturday
    assert daily_run(tmp_path, ["2026-11-25", "2026-11-27"], "2026-11-26", run) == []   # Thanksgiving
    assert calls == []
    assert "not a trading day" in (tmp_path / "logs" / "daily_run.log").read_text(encoding="utf-8")


def test_weekly_re_tests_run_on_the_last_trading_day_of_the_week(tmp_path):
    run, calls = recorder()
    daily_run(tmp_path, WEEK, "2026-11-13", run)                     # Friday
    assert calls == EVERY_DAY + ["news-archive", "walk-forward", "news-test", "events-score", "model-test",
                             "kronos-test"]
    assert is_last_trading_day_of_week(["2026-11-25", "2026-11-26"], "2026-11-26")   # short week
    assert not is_last_trading_day_of_week(WEEK, "2026-11-12")


def test_a_failed_step_does_not_stop_the_next_ones(tmp_path):
    run, calls = recorder({"fetch": 1, "research": 1})
    results = daily_run(tmp_path, WEEK, "2026-11-11", run)
    assert calls == EVERY_DAY                                        # paper's own guards decide
    assert dict(results) == {"fetch prices": 1, "model prices": 0, "company filings (SEC)": 0, "model scores": 0,
                             "paper trading": 0, "Kronos scores": 0, "research notes (Gemini)": 1,
                             "earnings releases (SEC + Gemini)": 0, "bot league": 0, "trade plan": 0}
    assert "problems in: fetch prices, research notes (Gemini)" in (
        tmp_path / "logs" / "daily_run.log").read_text(encoding="utf-8")


def test_a_crash_before_the_run_log_opens_is_still_recorded(tmp_path, monkeypatch):
    """Under pythonw there is no console: a startup error must land in the log and as an alert."""
    import pytest

    import main
    from tradebot import db

    def broken(cfg, args):
        raise PermissionError("database is locked")

    monkeypatch.setattr(main, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(main, "load_config", lambda: {"db_path": str(tmp_path / "t.db")})
    monkeypatch.setattr(main, "cmd_daily", broken)
    with pytest.raises(SystemExit) as stop:
        main.run_daily_guarded(None)
    assert stop.value.code == 1
    text = (tmp_path / "logs" / "daily_run.log").read_text(encoding="utf-8")
    assert "Crashed: PermissionError: database is locked" in text and "Traceback" in text
    conn = db.connect(str(tmp_path / "t.db"))
    assert conn.execute("select title from alerts").fetchall() == [("Daily run crashed",)]
