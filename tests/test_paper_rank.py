"""The paper account following a league rank bot: tickers, the re-pick schedule, the plan, and a full run."""
import argparse

import numpy as np
import pandas as pd
import pytest

import main
from tradebot import db, paper_rank
from tradebot.broker import PositionInfo
from tradebot.league import BotSpec, simulate

RISK = {"max_position_pct": 0.04, "max_total_exposure_pct": 1.0, "max_risk_per_position_pct": 0.015,
        "stop_cooldown_bars": 3, "daily_loss_limit_pct": 0.03, "min_order_notional": 1.0, "allow_live": False}
DAYS = pd.bdate_range("2026-11-02", periods=12)
KEYS = [d.strftime("%Y-%m-%d") for d in DAYS]
NAMES = list("ABCDEF")


def series(values, days=DAYS):
    return pd.Series(values, index=days[:len(values)], dtype=float)


# ---------------------------------------------------------------- same shares?

def test_the_same_shares_match_even_when_one_copy_is_adjusted_for_a_dividend():
    ours = series([100, 101, 99, 102, 103, 104])
    assert paper_rank.same_shares(ours, ours.copy())
    adjusted = ours * [1.012, 1.012, 1.012, 1.0, 1.0, 1.0]       # one step, about one dividend
    assert paper_rank.same_shares(ours, adjusted)


def test_another_company_under_the_old_ticker_does_not_match():
    ours = series([100, 101, 99, 102, 103, 104])
    other = series([30, 30.5, 30.1, 29.8, 30.9, 31.0])            # a different price level altogether
    assert not paper_rank.same_shares(ours, other)
    lookalike = ours * [1.0, 1.01, 0.995, 1.004, 0.99, 1.0]       # near the same level but moving on its own
    assert not paper_rank.same_shares(ours, lookalike)
    assert not paper_rank.same_shares(ours.iloc[:2], ours.iloc[:2])   # too few days to tell


def test_the_ticker_map_is_read_from_its_file(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("# comment\nsymbol,today\nFB,META\nA,A\n", encoding="utf-8")
    assert paper_rank.read_ticker_map(path) == {"FB": "META", "A": "A"}
    assert paper_rank.read_ticker_map(tmp_path / "missing.csv") == {}


# ---------------------------------------------------------------- the re-pick schedule

def _sim_pick_days(scores, rebalance_days=5):
    """The days the league simulator picked on, read from when its orders filled (the next day)."""
    prices = pd.DataFrame(10.0, index=DAYS, columns=NAMES)
    spec = BotSpec("rank", "rank (ridge)", "wide", tuple(NAMES), {}, dict(RISK, max_position_pct=0.5),
                   False, None, "ridge", 1, rebalance_days)
    result = simulate(prices, prices, scores, spec, 100_000, 0)
    fills = sorted({t[0] for t in result.trades if t[2] == "buy"})
    return [KEYS[KEYS.index(f) - 1] for f in fills]


def test_the_pick_days_are_the_league_simulators_own():
    # A new favourite every day, so the simulator trades on every re-pick and its picks can be read off.
    scores = pd.DataFrame(0.0, index=DAYS, columns=NAMES)
    for i, day in enumerate(DAYS):
        scores.loc[day, NAMES[i % len(NAMES)]] = 1.0
    scores.iloc[:2] = np.nan                                          # no scores for the first two days
    scored = {KEYS[i] for i in range(2, len(KEYS))}
    assert paper_rank.pick_days(KEYS, scored, KEYS[0], 5) == [KEYS[2], KEYS[7]]
    assert _sim_pick_days(scores) == [KEYS[2], KEYS[7]]
    assert paper_rank.pick_days(KEYS, set(KEYS), KEYS[4], 5) == [KEYS[4], KEYS[9]]   # counted from `start`


# ---------------------------------------------------------------- the plan

def bot(top_n=2, rebalance_days=5):
    return BotSpec("rank-test", "rank (gbm)", "wide", tuple(NAMES), {}, dict(RISK), True, KEYS[0], "gbm",
                   top_n, rebalance_days)


@pytest.fixture
def model(tmp_path):
    """A model database with flat prices and scores that rank A > B > C > D > E > F every day."""
    mconn = db.connect(str(tmp_path / "m.db"))
    db.init_db(mconn)
    rows = [(s, d, 10.0, 10.0, 10.0, 10.0 + i * 0.1, 1000.0) for s in NAMES for i, d in enumerate(KEYS)]
    db.upsert_prices(mconn, pd.DataFrame(rows, columns=["symbol", "date", "open", "high", "low", "close", "volume"]))
    mconn.executemany("INSERT INTO model_scores VALUES (?,?,?,?)",
                      [("gbm", d, s, float(len(NAMES) - j)) for d in KEYS for j, s in enumerate(NAMES)])
    mconn.commit()
    conn = db.connect(str(tmp_path / "t.db"))
    db.init_db(conn)
    return conn, mconn


def closes_from(mconn, rename=None, broken=()):
    """closes_today for a fake broker: the model's own closes under today's tickers, except `broken` ones."""
    rename = rename or {}

    def get(tickers, start):
        out = {}
        back = {v: k for k, v in rename.items()}
        for t in tickers:
            close = db.load_close(mconn, back.get(t, t))
            out[t] = close * (np.linspace(1, 1.1, len(close)) if t in broken else 1.0)
        return pd.DataFrame(out)
    return get


def test_the_first_run_picks_the_best_scores_under_todays_tickers(model):
    conn, mconn = model
    tickers = {s: s for s in NAMES} | {"A": "AAA"}                   # A was renamed since 2015
    plan = paper_rank.plan(conn, mconn, bot(), {}, set(), KEYS[-1], tickers,
                           closes_from(mconn, {"A": "AAA"}), stale=False)
    assert plan.repick and plan.why == "first run following this bot"
    assert plan.targets == {"AAA": 1.0, "B": 1.0} and plan.close_unlisted
    assert plan.picks[0][:2] == ("A", "AAA")


def test_unknown_tickers_cooldowns_and_mismatched_prices_are_skipped_for_the_next_best(model):
    conn, mconn = model
    tickers = {s: s for s in NAMES if s != "A"}                       # no known ticker today for A
    db.log_stop(conn, "B", KEYS[-2], -0.40)                           # B stopped out one session ago
    plan = paper_rank.plan(conn, mconn, bot(), {}, set(), KEYS[-1], tickers,
                           closes_from(mconn, broken={"C"}), stale=False)
    assert plan.targets == {"D": 1.0, "E": 1.0}
    reasons = " | ".join(plan.skipped)
    assert "A: no known ticker today" in reasons and "B (B): stop-loss cooldown" in reasons
    assert "C (C): its price under C does not match" in reasons


def test_between_re_picks_only_stop_losses_are_traded(model):
    conn, mconn = model
    db.set_setting(conn, paper_rank.LAST_PICK, KEYS[10])              # picked yesterday (a schedule day)
    plan = paper_rank.plan(conn, mconn, bot(), {"A": 4000.0, "B": 4000.0}, {"B"}, KEYS[11],
                           {s: s for s in NAMES}, closes_from(mconn), stale=False)
    assert not plan.repick and plan.targets == {"B": 0.0} and not plan.close_unlisted
    assert "Next re-pick in 4 trading day(s)" in plan.why


def test_a_missed_re_pick_is_caught_up_and_stale_scores_block_it(model):
    conn, mconn = model
    db.set_setting(conn, paper_rank.LAST_PICK, KEYS[1])               # the day-5 re-pick never happened
    plan = paper_rank.plan(conn, mconn, bot(), {}, set(), KEYS[-1], {s: s for s in NAMES},
                           closes_from(mconn), stale=False)
    assert plan.repick and "catching up" in plan.why
    stale = paper_rank.plan(conn, mconn, bot(), {"A": 4000.0}, {"A"}, KEYS[-1], {s: s for s in NAMES},
                            closes_from(mconn), stale=True)
    assert not stale.repick and stale.targets == {"A": 0.0}


# ---------------------------------------------------------------- a full paper run

@pytest.fixture
def follower(bot, model, tmp_path, monkeypatch):
    """The conftest paper bot, set to follow a rank bot on the model database above."""
    conn, mconn = model
    (tmp_path / "tickers.csv").write_text("symbol,today\n" + "".join(f"{s},{s}\n" for s in NAMES),
                                          encoding="utf-8")
    bot.cfg.update({
        "paper_bot": {"follow": "rank-test", "tickers": str(tmp_path / "tickers.csv"), "strategy": "buy_and_hold",
                      "symbols": ["AAA"], "close_unlisted": True},
        "universes": {"wide": NAMES},
        "model": {"universe": "wide", "prices_path": str(tmp_path / "m.db"), "horizon_days": 5,
                  "first_test_year": 2026, "top_n": 2, "models": {"gbm": {}}},
        "league": {"bots": [{"name": "rank-test", "model": "gbm", "universe": "wide",
                             "risk": {"max_position_pct": 0.04}, "start": KEYS[0]}]},
        "risk": dict(RISK, max_position_pct=0.20)})
    bot.conn = db.connect(bot.cfg["db_path"])
    monkeypatch.setattr(paper_rank, "today_closes", lambda tickers, start, key, secret: closes_from(mconn)(tickers, start))
    bot.broker.expected_session = KEYS[-1]
    return bot


def test_the_paper_account_buys_the_picks_and_sells_what_is_not_picked(follower):
    follower.broker.held = {"NVDA": PositionInfo(18_000.0, 0.02), "A": PositionInfo(4_000.0, 0.01)}
    b = follower.run()
    assert b.closed == ["NVDA"] and b.bought == ["B"]                 # A is held already, at its 4% target
    text = follower.log_text()
    assert "Following rank-test" in text and "stop-loss at -37.5%" in text and "Picks (2): A, B" in text
    trades = db.trades_df(follower.conn)
    assert set(trades["strategy"]) == {"rank-test"}
    assert db.get_setting(follower.conn, paper_rank.LAST_PICK) == KEYS[-1]


def test_a_dry_run_records_no_re_pick(follower):
    follower.run(execute=False)
    assert db.get_setting(follower.conn, paper_rank.LAST_PICK) is None


def test_stale_scores_let_only_stop_losses_through(follower):
    follower.broker.expected_session = "2026-11-18"                   # a session the model has no scores for
    follower.broker.held = {"A": PositionInfo(2_000.0, -0.40), "B": PositionInfo(4_000.0, 0.0)}
    b = follower.run()
    assert b.closed == ["A"] and b.bought == []
    assert "Run model-fetch and model-score first" in follower.log_text()


def test_following_a_rule_bot_or_an_unknown_bot_is_refused(follower):
    follower.cfg["paper_bot"]["follow"] = "nobody"
    with pytest.raises(SystemExit, match="no league bot has that name"):
        follower.run()
    follower.cfg["league"]["bots"].append({"name": "rules", "strategy": "buy_and_hold", "symbols": ["AAA"]})
    follower.cfg["paper_bot"]["follow"] = "rules"
    with pytest.raises(SystemExit, match="must name a rank bot"):
        follower.run()


def test_the_real_config_follows_a_rank_bot_with_a_stop_sized_to_its_positions():
    from tradebot.config import load_config
    from tradebot.risk import stop_loss_pct
    cfg = load_config()
    followed = paper_rank.followed_bot(cfg, cfg["paper_bot"]["follow"])
    assert followed.model and followed.top_n == 25
    assert stop_loss_pct(followed.risk) == pytest.approx(0.375)
    assert cfg["risk"]["allow_live"] is False


def test_a_failed_re_pick_still_lets_the_stop_loss_through(follower, monkeypatch):
    def broken(tickers, start, key, secret):
        raise ConnectionError("market data unavailable")
    monkeypatch.setattr(paper_rank, "today_closes", broken)
    follower.broker.held = {"A": PositionInfo(2_000.0, -0.40), "B": PositionInfo(4_000.0, 0.0)}
    b = follower.run()
    assert b.closed == ["A"] and b.bought == []
    assert "could not be planned" in follower.log_text()
    assert db.get_setting(follower.conn, paper_rank.LAST_PICK) is None
    titles = [t for (t,) in follower.conn.execute("SELECT title FROM alerts")]
    assert "Paper bot could not plan its re-pick" in titles
