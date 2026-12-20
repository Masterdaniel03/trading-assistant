"""SQLite storage: prices, signals, trades, equity snapshots.

Everything the system sees or does is recorded here, so results are
reproducible and can be analyzed later (and shown on a resume/dashboard).
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS prices (
    symbol TEXT NOT NULL,
    date   TEXT NOT NULL,          -- YYYY-MM-DD
    open REAL, high REAL, low REAL, close REAL, volume REAL,
    PRIMARY KEY (symbol, date)
);

CREATE TABLE IF NOT EXISTS signals (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts        TEXT NOT NULL,       -- when the signal was generated (UTC)
    symbol    TEXT NOT NULL,
    strategy  TEXT NOT NULL,       -- e.g. sma_crossover, llm_news
    target    REAL NOT NULL,       -- target position 0..1 (fraction of max size)
    reason    TEXT
);

CREATE TABLE IF NOT EXISTS trades (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         TEXT NOT NULL,
    account    TEXT NOT NULL,      -- alpaca_paper | alpaca_live | fidelity_manual
    symbol     TEXT NOT NULL,
    side       TEXT NOT NULL CHECK (side IN ('buy','sell')),
    qty        REAL,
    notional   REAL,
    price      REAL,
    fees       REAL DEFAULT 0,
    strategy   TEXT,
    followed_ai INTEGER,           -- manual trades: 1 = followed AI signal, 0 = own call
    order_id   TEXT,
    notes      TEXT,
    status     TEXT                -- broker orders: accepted, filled, canceled, ...
);

CREATE TABLE IF NOT EXISTS stop_events (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    ts      TEXT NOT NULL,
    symbol  TEXT NOT NULL,
    date    TEXT NOT NULL,         -- latest price date when the stop fired
    pl_pct  REAL NOT NULL          -- return from entry, e.g. -0.08
);

CREATE TABLE IF NOT EXISTS equity_snapshots (
    ts      TEXT NOT NULL,
    account TEXT NOT NULL,
    equity  REAL NOT NULL,
    cash    REAL,
    PRIMARY KEY (ts, account)
);

-- End-of-day account value as the broker reports it (one row per day).
CREATE TABLE IF NOT EXISTS equity_daily (
    account TEXT NOT NULL,
    date    TEXT NOT NULL,         -- YYYY-MM-DD, New York
    equity  REAL NOT NULL,
    PRIMARY KEY (account, date)
);

-- What the account held at the last sync (replaced each time, not a history).
CREATE TABLE IF NOT EXISTS positions (
    account         TEXT NOT NULL,
    symbol          TEXT NOT NULL,
    qty             REAL,
    avg_entry_price REAL,
    market_value    REAL NOT NULL,
    unrealized_plpc REAL NOT NULL, -- return from average entry, e.g. -0.08
    ts              TEXT NOT NULL, -- when this snapshot was taken (UTC)
    PRIMARY KEY (account, symbol)
);

CREATE TABLE IF NOT EXISTS news (
    id         TEXT NOT NULL,      -- the provider's article id
    symbol     TEXT NOT NULL,
    created_at TEXT NOT NULL,      -- UTC
    headline   TEXT NOT NULL,
    summary    TEXT,
    source     TEXT,
    url        TEXT,
    PRIMARY KEY (id, symbol)
);

-- One row per research attempt, kept or not, so every LLM answer can be audited.
CREATE TABLE IF NOT EXISTS research (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            TEXT NOT NULL,
    symbol        TEXT NOT NULL,
    as_of         TEXT NOT NULL,   -- latest price date the model was shown
    model         TEXT NOT NULL,
    cache_key     TEXT NOT NULL,   -- same inputs => same key, so a repeat run reuses the answer
    status        TEXT NOT NULL,   -- ok | no_news | rejected | error
    detail        TEXT,            -- why it was rejected or failed
    stance        TEXT,            -- bullish | neutral | bearish
    confidence    REAL,
    target        REAL,
    summary       TEXT,
    reasoning     TEXT,
    risks         TEXT,            -- JSON list
    sources       TEXT,            -- JSON list of the cited headlines
    news_ids      TEXT,            -- JSON list of every article shown to the model
    input_tokens  INTEGER,
    output_tokens INTEGER
);

-- Things the user should hear about: a failed run, a stop-loss, a blocked day.
CREATE TABLE IF NOT EXISTS alerts (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    ts        TEXT NOT NULL,       -- UTC
    level     TEXT NOT NULL,       -- info | warning | error
    source    TEXT,                -- which part raised it, e.g. daily, paper
    title     TEXT NOT NULL,
    detail    TEXT,
    delivered TEXT,                -- channels that took it, e.g. "desktop, ntfy"
    failed    TEXT,                -- channels that did not, with the reason
    read      INTEGER NOT NULL DEFAULT 0
);

-- One row per unattended run, so the dashboard can show what happened without the log file.
CREATE TABLE IF NOT EXISTS daily_runs (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    session  TEXT NOT NULL,        -- the New York trading day the run was for
    started  TEXT NOT NULL,        -- UTC
    finished TEXT,
    status   TEXT NOT NULL,        -- running | ok | failed
    steps    TEXT                  -- JSON list of {name, code, seconds, output}
);

-- Small switches set from the dashboard or the command line (e.g. paused = 1).
CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    ts    TEXT NOT NULL
);

-- The bot league: simulated bots, each with its own strategy and list of symbols.
CREATE TABLE IF NOT EXISTS league_bots (
    name      TEXT PRIMARY KEY,
    spec      TEXT NOT NULL,       -- JSON of everything that decides its trades
    frozen_on TEXT NOT NULL,       -- last price date when this spec was first seen;
                                   -- days after it are the live (no-hindsight) record
    updated   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS league_equity (
    bot TEXT NOT NULL, date TEXT NOT NULL, equity REAL NOT NULL, cash REAL NOT NULL,
    PRIMARY KEY (bot, date)
);
CREATE TABLE IF NOT EXISTS league_trades (
    bot TEXT NOT NULL, date TEXT NOT NULL, symbol TEXT NOT NULL, side TEXT NOT NULL,
    qty REAL NOT NULL, price REAL NOT NULL, notional REAL NOT NULL, reason TEXT
);
CREATE INDEX IF NOT EXISTS league_trades_bot ON league_trades (bot, date);
-- The ranking model's score for each stock on each day. Written once, never changed.
CREATE TABLE IF NOT EXISTS model_scores (
    model TEXT NOT NULL, date TEXT NOT NULL, symbol TEXT NOT NULL, score REAL NOT NULL,
    PRIMARY KEY (model, date, symbol)
);
-- One row per verdict (tradebot/verdict.py), kept so verdicts can be scored on later prices.
CREATE TABLE IF NOT EXISTS verdicts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT NOT NULL,     -- when it was written, UTC
    symbol      TEXT NOT NULL,     -- today's ticker
    as_of       TEXT NOT NULL,     -- the latest close it used
    verdict     TEXT NOT NULL,     -- hold off | buy | avoid | no clear answer
    lean        INTEGER NOT NULL,  -- net lean of the unproven votes (information only)
    proven_lean INTEGER NOT NULL,  -- net lean of the votes that passed their tests
    warnings    TEXT,              -- JSON list of SEC warnings
    signals     TEXT,              -- JSON list of what each signal said
    text        TEXT NOT NULL      -- the verdict as shown
);
-- One row per stock in each trade plan (tradebot/plan.py), kept so plans can be scored on later prices.
CREATE TABLE IF NOT EXISTS plans (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    ts           TEXT NOT NULL,     -- when it was made, UTC
    as_of        TEXT NOT NULL,     -- the latest close it used
    model        TEXT NOT NULL,
    ticker       TEXT NOT NULL,     -- today's ticker
    model_symbol TEXT,              -- the model's (2015) ticker
    kind         TEXT NOT NULL,     -- buy | keep | sell | look | none
    rank         INTEGER,
    n            INTEGER,
    last_close   REAL,
    entry        TEXT,              -- the open to buy at
    recheck      TEXT,              -- the close after which it is re-checked
    sell_on      TEXT,              -- the open it would be sold at, and the estimate's date
    limit_price  REAL,
    stop         REAL,
    est_low      REAL,
    est_mid      REAL,
    est_high     REAL,
    qty          REAL,              -- holdings: shares and average cost
    avg_cost     REAL,
    UNIQUE (as_of, model, ticker, kind)
);
CREATE TABLE IF NOT EXISTS league_positions (
    bot TEXT NOT NULL, symbol TEXT NOT NULL, qty REAL NOT NULL, entry_price REAL,
    last_price REAL, value REAL NOT NULL,
    PRIMARY KEY (bot, symbol)
);
"""


def now_utc(timespec: str = "seconds") -> str:
    return datetime.now(timezone.utc).isoformat(timespec=timespec)


def connect(db_path: str) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    # Databases made before a column existed get it added here.
    columns = {row[1] for row in conn.execute("PRAGMA table_info(trades)")}
    if "status" not in columns:
        conn.execute("ALTER TABLE trades ADD COLUMN status TEXT")
    conn.commit()


# ---------- prices ----------
def upsert_prices(conn: sqlite3.Connection, df: pd.DataFrame) -> int:
    """df columns: symbol, date, open, high, low, close, volume."""
    rows = df[["symbol", "date", "open", "high", "low", "close", "volume"]].itertuples(index=False)
    cur = conn.executemany(
        "INSERT OR REPLACE INTO prices VALUES (?,?,?,?,?,?,?)", list(rows)
    )
    conn.commit()
    return cur.rowcount


def load_close(conn: sqlite3.Connection, symbol: str) -> pd.Series:
    df = pd.read_sql_query(
        "SELECT date, close FROM prices WHERE symbol = ? AND close IS NOT NULL ORDER BY date",
        conn, params=(symbol,), parse_dates=["date"],
    )
    return df.set_index("date")["close"].rename(symbol)


def load_ohlcv(conn: sqlite3.Connection, symbols: list[str]) -> pd.DataFrame:
    """Long table of daily bars for several symbols: symbol, date, open, close, volume."""
    marks = ",".join("?" * len(symbols))
    return pd.read_sql_query(
        f"""SELECT symbol, date, open, close, volume FROM prices
            WHERE symbol IN ({marks}) AND close IS NOT NULL AND open IS NOT NULL
            ORDER BY date, symbol""", conn, params=list(symbols), parse_dates=["date"])


def last_price_date(conn: sqlite3.Connection, symbol: str) -> str | None:
    row = conn.execute("SELECT MAX(date) FROM prices WHERE symbol = ? AND close IS NOT NULL",
                       (symbol,)).fetchone()
    return row[0] if row else None


# ---------- signals / trades / equity ----------
def log_signal(conn, symbol, strategy, target, reason=None) -> bool:
    """Record a signal. Skips (returns False) if it repeats the latest signal
    for this symbol/strategy, so re-running `signals` doesn't add duplicates."""
    last = conn.execute(
        "SELECT target, reason FROM signals WHERE symbol = ? AND strategy = ? "
        "ORDER BY id DESC LIMIT 1", (symbol, strategy),
    ).fetchone()
    if last is not None and last[0] == float(target) and last[1] == reason:
        return False
    conn.execute(
        "INSERT INTO signals (ts, symbol, strategy, target, reason) VALUES (?,?,?,?,?)",
        (now_utc(), symbol, strategy, float(target), reason),
    )
    conn.commit()
    return True


def log_trade(conn, account, symbol, side, qty=None, notional=None, price=None,
              fees=0.0, strategy=None, followed_ai=None, order_id=None, notes=None,
              ts=None, status=None) -> int:
    cur = conn.execute(
        """INSERT INTO trades (ts, account, symbol, side, qty, notional, price, fees,
                               strategy, followed_ai, order_id, notes, status)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (ts or now_utc(), account, symbol.upper(), side, qty, notional, price, fees,
         strategy, followed_ai, order_id, notes, status),
    )
    conn.commit()
    return cur.lastrowid


SETTLED = ("filled", "canceled", "expired", "rejected", "replaced")


def open_trades(conn, account) -> list[tuple]:
    """Broker orders whose outcome isn't recorded yet: (id, ts, symbol, side, order_id)."""
    marks = ",".join("?" * len(SETTLED))
    return conn.execute(
        f"""SELECT id, ts, symbol, side, order_id FROM trades
            WHERE account = ? AND order_id IS NOT NULL AND order_id != ''
              AND (status IS NULL OR status NOT IN ({marks}))
            ORDER BY id""", (account, *SETTLED)).fetchall()


def update_trade(conn, trade_id, status, filled_qty=None, filled_price=None) -> None:
    """Record an order's outcome. A fill replaces the planned dollar amount
    with what was actually traded."""
    if filled_qty and filled_price:
        conn.execute("UPDATE trades SET status = ?, qty = ?, price = ?, notional = ? WHERE id = ?",
                     (status, filled_qty, filled_price, filled_qty * filled_price, trade_id))
    else:
        conn.execute("UPDATE trades SET status = ? WHERE id = ?", (status, trade_id))
    conn.commit()


def log_stop(conn, symbol, date, pl_pct) -> None:
    conn.execute("INSERT INTO stop_events (ts, symbol, date, pl_pct) VALUES (?,?,?,?)",
                 (now_utc(), symbol, date, float(pl_pct)))
    conn.commit()


def last_stop_date(conn, symbol) -> str | None:
    row = conn.execute("SELECT MAX(date) FROM stop_events WHERE symbol = ?", (symbol,)).fetchone()
    return row[0] if row else None


def log_equity(conn, account, equity, cash=None, ts=None) -> None:
    """Add one snapshot. The time is kept to the microsecond and bumped if it
    is already taken, so two snapshots can never overwrite each other."""
    ts = ts or now_utc("microseconds")
    while conn.execute("SELECT 1 FROM equity_snapshots WHERE ts = ? AND account = ?",
                       (ts, account)).fetchone():
        ts = (datetime.fromisoformat(ts) + timedelta(microseconds=1)).isoformat(timespec="microseconds")
    conn.execute("INSERT INTO equity_snapshots VALUES (?,?,?,?)", (ts, account, float(equity), cash))
    conn.commit()


def save_equity_daily(conn, account, rows) -> None:
    """rows: (date, equity) pairs. A day already stored takes the newer value."""
    conn.executemany("INSERT OR REPLACE INTO equity_daily VALUES (?,?,?)",
                     [(account, day, float(equity)) for day, equity in rows])
    conn.commit()


def save_positions(conn, account, positions: dict) -> None:
    """Replace the stored holdings with the current ones.
    positions: symbol -> object with market_value, unrealized_plpc, qty, avg_entry_price."""
    ts = now_utc()
    conn.execute("DELETE FROM positions WHERE account = ?", (account,))
    conn.executemany(
        "INSERT INTO positions VALUES (?,?,?,?,?,?,?)",
        [(account, symbol, getattr(p, "qty", None), getattr(p, "avg_entry_price", None),
          float(p.market_value), float(p.unrealized_plpc), ts) for symbol, p in positions.items()])
    conn.commit()


def trades_df(conn) -> pd.DataFrame:
    return pd.read_sql_query("SELECT * FROM trades ORDER BY ts", conn)


# ---------- news / research ----------
def save_news(conn, items) -> None:
    """items: objects with id, symbol, created_at, headline, summary, source, url."""
    conn.executemany(
        "INSERT OR REPLACE INTO news VALUES (?,?,?,?,?,?,?)",
        [(i.id, i.symbol, i.created_at.isoformat(timespec="seconds"), i.headline, i.summary,
          i.source, i.url) for i in items],
    )
    conn.commit()


RESEARCH_FIELDS = ("symbol", "as_of", "model", "cache_key", "status", "detail", "stance",
                   "confidence", "target", "summary", "reasoning", "risks", "sources",
                   "news_ids", "input_tokens", "output_tokens")


def save_research(conn, **fields) -> int:
    unknown = set(fields) - set(RESEARCH_FIELDS)
    if unknown:
        raise ValueError(f"Unknown research fields: {sorted(unknown)}")
    names = ["ts", *fields]
    cur = conn.execute(
        f"INSERT INTO research ({', '.join(names)}) VALUES ({', '.join('?' * len(names))})",
        (now_utc(), *fields.values()),
    )
    conn.commit()
    return cur.lastrowid


def find_research(conn, cache_key: str) -> dict | None:
    """The latest kept answer for exactly these inputs, if there is one."""
    cur = conn.execute(
        "SELECT * FROM research WHERE cache_key = ? AND status = 'ok' ORDER BY id DESC LIMIT 1",
        (cache_key,))
    row = cur.fetchone()
    return dict(zip([c[0] for c in cur.description], row)) if row else None


def research_df(conn) -> pd.DataFrame:
    return pd.read_sql_query("SELECT * FROM research ORDER BY id", conn)


# ---------- alerts, runs, settings ----------
def add_alert(conn, level, title, detail=None, source=None, delivered=None, failed=None) -> int:
    cur = conn.execute(
        "INSERT INTO alerts (ts, level, source, title, detail, delivered, failed) VALUES (?,?,?,?,?,?,?)",
        (now_utc(), level, source, title, detail, delivered, failed))
    conn.commit()
    return cur.lastrowid


def alerts_df(conn, unread_only: bool = False, limit: int = 100) -> pd.DataFrame:
    where = "WHERE read = 0" if unread_only else ""
    return pd.read_sql_query(f"SELECT * FROM alerts {where} ORDER BY id DESC LIMIT ?", conn, params=(limit,))


def mark_alerts_read(conn) -> None:
    conn.execute("UPDATE alerts SET read = 1 WHERE read = 0")
    conn.commit()


def start_run(conn, session: str) -> int:
    cur = conn.execute("INSERT INTO daily_runs (session, started, status) VALUES (?,?,'running')",
                       (session, now_utc()))
    conn.commit()
    return cur.lastrowid


def finish_run(conn, run_id: int, status: str, steps_json: str) -> None:
    conn.execute("UPDATE daily_runs SET finished = ?, status = ?, steps = ? WHERE id = ?",
                 (now_utc(), status, steps_json, run_id))
    conn.commit()


def runs_df(conn, limit: int = 30) -> pd.DataFrame:
    return pd.read_sql_query("SELECT * FROM daily_runs ORDER BY id DESC LIMIT ?", conn, params=(limit,))


def get_setting(conn, key: str, default: str | None = None) -> str | None:
    row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    return row[0] if row else default


def set_setting(conn, key: str, value: str) -> None:
    conn.execute("INSERT OR REPLACE INTO settings VALUES (?,?,?)", (key, str(value), now_utc()))
    conn.commit()


def is_paused(conn) -> bool:
    return get_setting(conn, "paused", "0") == "1"
