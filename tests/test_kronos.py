"""Kronos as a stock ranker: the NumPy forward pass, its point-in-time inputs, scoring, the test and the league bot."""
import sqlite3

import numpy as np
import pandas as pd
import pytest

from tradebot import db, kronos_model, kronos_numpy as kn, rankmodel, verdict

KC = {"name": "kronos", "weights": "NeoQuasar/Kronos-small", "weights_revision": "901c26c1332695a2a8f243eb2f37243a37bea320",
      "tokenizer": "NeoQuasar/Kronos-Tokenizer-base", "tokenizer_revision": "0e0117387f39004a9016484a186a908917e22426",
      "first_day": "2024-07-01", "lookback": 20, "pred_len": 3, "samples": 2, "temperature": 0.6, "top_p": 0.9,
      "seed": 1, "batch_size": 4, "workers": 1, "test": {"min_t": 2.0, "min_days": 10}}


# ---------------------------------------------------------------- the NumPy forward pass

def tiny_stack(d=8, heads=2, seed=0):
    rng = np.random.default_rng(seed)
    w = {"t.0.norm1.weight": np.ones(d, np.float32), "t.0.norm2.weight": np.ones(d, np.float32),
         "t.0.self_attn.rotary.inv_freq": (1.0 / 10000 ** (np.arange(0, d // heads, 2) / (d // heads))).astype(np.float32)}
    for m in "qkv":
        w[f"t.0.self_attn.{m}_proj.weight"] = rng.normal(size=(d, d)).astype(np.float32)
        w[f"t.0.self_attn.{m}_proj.bias"] = rng.normal(size=d).astype(np.float32)
    w["t.0.self_attn.out_proj.weight"] = rng.normal(size=(d, d)).astype(np.float32)
    w["t.0.self_attn.out_proj.bias"] = np.zeros(d, np.float32)
    for name, shape in (("w1", (16, d)), ("w3", (16, d)), ("w2", (d, 16))):
        w[f"t.0.ffn.{name}.weight"] = rng.normal(size=shape).astype(np.float32) * 0.3
    return kn.Stack(w, "t.", 1, heads)


def test_adding_positions_one_at_a_time_gives_what_a_full_recompute_gives():
    stack = tiny_stack()
    x = np.random.default_rng(1).normal(size=(2, 6, 8)).astype(np.float32)
    full = stack(x, stack.new_cache(2, 6, 8))
    cache = stack.new_cache(2, 6, 8)
    parts = [stack(x[:, :3], cache)] + [stack(x[:, i:i + 1], cache) for i in range(3, 6)]
    np.testing.assert_allclose(np.concatenate(parts, 1), full, rtol=1e-4, atol=1e-5)


def test_a_position_never_sees_later_positions():
    stack = tiny_stack()
    x = np.random.default_rng(2).normal(size=(1, 5, 8)).astype(np.float32)
    changed = x.copy()
    changed[:, 3:] += 10.0
    a, b = (stack(v, stack.new_cache(1, 5, 8)) for v in (x, changed))
    np.testing.assert_allclose(a[:, :3], b[:, :3], rtol=1e-5)


def test_nucleus_sampling_keeps_the_likely_tokens_and_the_first_past_the_threshold():
    probs = np.array([[0.5, 0.3, 0.15, 0.05]])
    logits = np.log(probs).astype(np.float32)
    drawn = {int(kn.sample(logits, 1.0, 0.7, np.array([u]))[0]) for u in np.linspace(0.001, 0.999, 200)}
    assert drawn == {0, 1}                     # 0.5 alone is under 0.7, so 0.3 is kept too; the rest are cut
    assert int(kn.sample(logits, 1.0, 1.0, np.array([0.99]))[0]) == 3


def test_time_features_follow_the_original_order():
    assert kn.time_features(pd.DatetimeIndex(["2024-07-01"])).tolist() == [[0, 0, 0, 1, 7]]


def _cached_weights_or_skip():
    from huggingface_hub import hf_hub_download
    try:
        for repo, rev in ((KC["weights"], KC["weights_revision"]), (KC["tokenizer"], KC["tokenizer_revision"])):
            hf_hub_download(repo, "model.safetensors", revision=rev, local_files_only=True)
    except Exception:  # noqa: BLE001 - not downloaded on this machine
        pytest.skip("the Kronos weights are not downloaded here (python main.py kronos-score downloads them)")


def candles(n=40, seed=3):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    days = pd.bdate_range("2025-01-02", periods=n)
    return pd.DataFrame({"open": close * (1 + rng.normal(0, 0.005, n)), "high": close * 1.01, "low": close * 0.99,
                         "close": close, "volume": rng.uniform(1e6, 2e6, n)}, index=days)


def test_the_numpy_version_matches_the_authors_pytorch_code():
    _cached_weights_or_skip()
    torch = pytest.importorskip("torch")
    from tradebot.kronos_vendor import Kronos, KronosTokenizer
    from tradebot.kronos_vendor.kronos import calc_time_stamps
    tok_t = KronosTokenizer.from_pretrained(KC["tokenizer"], revision=KC["tokenizer_revision"]).eval()
    mod_t = Kronos.from_pretrained(KC["weights"], revision=KC["weights_revision"]).eval()
    k = kn.Kronos.load(KC)
    w = [candles(seed=s) for s in (3, 4)]
    x = np.stack([np.column_stack([f[["open", "high", "low", "close", "volume"]].to_numpy(np.float32),
                                   (f["volume"] * f[["open", "high", "low", "close"]].mean(axis=1)).to_numpy(np.float32)])
                  for f in w])
    xs = np.clip((x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-5), -5, 5).astype(np.float32)
    stamp = np.stack([calc_time_stamps(pd.Series(f.index)).values for f in w])
    with torch.no_grad():
        t1, t2 = tok_t.encode(torch.from_numpy(xs), half=True)
        logits, ctx = mod_t.decode_s1(t1, t2, torch.from_numpy(stamp.astype(np.float32)))
        s1 = logits[:, -1].argmax(-1, keepdim=True)
        logits2 = mod_t.decode_s2(ctx, s1)[:, -1]
        rebuilt = tok_t.decode([t1, t2], half=True)
    n1, n2 = k.tokenizer.encode(xs)
    assert (n1 == t1.numpy()).all() and (n2 == t2.numpy()).all()
    context = k.model.step(n1, n2, stamp.astype(np.int64), k.model.stack.new_cache(2, 40, k.model.d))
    keys, values = k.model.cross_kv(context)
    np.testing.assert_allclose(k.model.s1_logits(context[:, -1]), logits[:, -1].numpy(), atol=1e-3)
    np.testing.assert_allclose(k.model.s2_logits(keys, values, context[:, -1], s1.numpy()[:, 0]), logits2.numpy(),
                               atol=1e-3)
    decoded = k.tokenizer.decode(n1, n2, k.tokenizer.decoder.new_cache(2, 40, k.tokenizer.d))
    np.testing.assert_allclose(decoded, rebuilt.numpy(), atol=1e-3)


def test_a_forecast_is_reproducible_and_does_not_depend_on_its_batch():
    _cached_weights_or_skip()
    k = kn.Kronos.load(KC)
    a, b = candles(seed=3), candles(seed=5)
    day = a.index[-1]
    alone = kronos_model.forecast_day(k, day, {"A": a}, KC)
    together = kronos_model.forecast_day(k, day, {"B": b, "A": a}, KC)
    assert alone[0] == pytest.approx(together[1], abs=1e-6)
    assert kronos_model.forecast_day(k, day, {"A": a}, KC) == alone


# ---------------------------------------------------------------- the inputs, point in time

def panels(n_days=60, symbols=("AAA", "BBB", "CCC"), start="2024-06-03"):
    days = pd.bdate_range(start, periods=n_days)
    rng = np.random.default_rng(0)
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n_days, len(symbols))), 0)),
                         index=days, columns=list(symbols))
    return {"open": close * 0.999, "high": close * 1.01, "low": close * 0.99, "close": close,
            "volume": close * 0 + 1e6}


def test_a_window_ends_on_its_day_and_uses_nothing_later():
    p = panels()
    day = p["close"].index[30]
    found = kronos_model.windows_for(p, day, 20)
    assert set(found) == {"AAA", "BBB", "CCC"} and all(w.index[-1] == day and len(w) == 20 for w in found.values())
    later = {k: v.copy() for k, v in p.items()}
    for v in later.values():
        v.iloc[31:] *= 3
    again = kronos_model.windows_for(later, day, 20)
    pd.testing.assert_frame_equal(found["AAA"], again["AAA"])


def test_stocks_without_a_candle_that_day_or_enough_history_are_left_out():
    p = panels()
    day = p["close"].index[30]
    p["close"].loc[day, "BBB"] = np.nan                       # no candle on the day
    p["close"].iloc[:25, 2] = np.nan                          # CCC: only 6 candles up to the day
    assert set(kronos_model.windows_for(p, day, 20)) == {"AAA"}


# ---------------------------------------------------------------- scoring days

@pytest.fixture
def mconn():
    conn = sqlite3.connect(":memory:")
    db.init_db(conn)
    return conn


def fake(day, found):
    return [float(w["close"].iloc[-1] / w["close"].iloc[-5] - 1) for w in found.values()]


def test_only_days_after_the_training_data_are_scored_and_a_rerun_adds_nothing(mconn, monkeypatch):
    monkeypatch.setattr(rankmodel, "MIN_NAMES", 2)
    p = panels()
    assert kronos_model.score_days(mconn, p, KC, predict=fake, say=lambda _: None) > 0
    first = mconn.execute("SELECT MIN(date) FROM model_scores").fetchone()[0]
    assert first == "2024-07-01"
    assert kronos_model.score_days(mconn, p, KC, predict=fake, say=lambda _: None) == 0
    assert kronos_model.audit(mconn, KC, p) == []
    with pytest.raises(ValueError, match="after 2024-06-30"):
        kronos_model.score_days(mconn, p, dict(KC, first_day="2024-06-28"), predict=fake, say=lambda _: None)


def test_the_audit_catches_a_score_inside_the_training_data(mconn):
    mconn.execute("INSERT INTO model_scores VALUES ('kronos', '2024-06-28', 'AAA', 0.1)")
    problems = kronos_model.audit(mconn, KC, panels())
    assert any("inside Kronos's training data" in p for p in problems)


def test_each_stock_and_day_has_its_own_seed():
    day = pd.Timestamp("2024-07-01")
    a, b = kronos_model.day_seed(KC, day, "AAA").random(), kronos_model.day_seed(KC, day, "AAA").random()
    assert a == b and a != kronos_model.day_seed(KC, day, "BBB").random()


# ---------------------------------------------------------------- the test and report

def test_the_report_compares_on_the_same_days_and_applies_the_pass_mark(mconn, monkeypatch):
    monkeypatch.setattr(rankmodel, "MIN_NAMES", 3)
    p = panels(n_days=120, symbols=tuple(f"S{i}" for i in range(8)))
    data = rankmodel.build_dataset(p, 5)
    kronos_model.score_days(mconn, p, KC, predict=fake, say=lambda _: None)
    gbm = rankmodel.load_scores(mconn, "kronos") * -1
    rows = gbm.stack().reset_index()
    rows.columns = ["date", "symbol", "score"]
    rows["date"] = rows["date"].dt.strftime("%Y-%m-%d")
    rankmodel.save_scores(mconn, "gbm", rows)
    mconn.execute("INSERT INTO model_scores VALUES ('gbm', '2024-06-03', 'S0', 1.0)")   # before Kronos's days
    results, days = kronos_model.evaluate(mconn, data, KC, ["gbm"], 2, 5.0)
    assert results["kronos"]["days"] == results["gbm"]["days"]
    report = kronos_model.render(results, days, KC, {"symbols": 8, "horizon": 5, "top_n": 2, "cost_bps": 5.0}, [])
    assert "Kronos test" in report and "Point-in-time audit" in report and "Passed:" in report
    record = verdict.model_record(report, "kronos")                 # the verdict reads it from here
    assert record is not None and record[1] == pytest.approx(results["kronos"]["ic"]["t_stat"], abs=0.01)
    ok, words = kronos_model.passed(results, dict(KC, test={"min_t": 2.0, "min_days": 10_000}))
    assert not ok and "not enough days" in words


# ---------------------------------------------------------------- league and verdict

def test_the_real_config_adds_a_kronos_bot_sized_like_the_one_the_paper_account_follows():
    from tradebot.config import load_config
    from tradebot.league import load_bots
    from tradebot.risk import stop_loss_pct
    cfg = load_config()
    bots = {b.name: b for b in load_bots(cfg)}
    k, g = bots["rank-kronos-sized"], bots["rank-gbm-sized"]
    assert k.model == "kronos" and k.start == cfg["kronos"]["first_day"] > kronos_model.TRAINING_DATA_ENDS
    assert (k.top_n, k.rebalance_days, stop_loss_pct(k.risk)) == (g.top_n, g.rebalance_days, stop_loss_pct(g.risk))
    assert "workers" not in k.params["model_settings"]          # speed settings never restart its record
    assert cfg["paper_bot"]["follow"] == "rank-gbm-sized"           # the paper account does not follow Kronos


def test_kronos_votes_on_its_own_in_a_verdict():
    signals = [verdict.Signal("gbm ranking model", "", 1, False, ""), verdict.Signal("ridge ranking model", "", 1, False, ""),
               verdict.Signal("Kronos candlestick model", "", -1, False, "")]
    assert [v[1] for v in verdict.votes(signals)] == [1, -1]
