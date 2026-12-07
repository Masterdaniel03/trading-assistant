"""Find the ticker each 2015 stock trades under today, so the paper bot can send orders for it.

    python scripts/build_tickers_today.py

Why: the ranking model reads prices by the tickers of 2015 (FB, PCLN), and
Alpaca's `asof` option follows each one through later renames. An order,
though, needs today's ticker (META, BKNG). A wrong guess would be worse than
none: some old tickers now belong to a different company (DOW was DowDuPont
and is now Dow Inc.; IR was Ingersoll-Rand plc, now Trane).

How: for every stock still trading in the model's price database, each
candidate ticker (the 2015 one first, then the known later names below) is
accepted only if Alpaca's closes under that ticker, asked without `asof`,
move exactly like the model's own closes for that stock over the last two
weeks (tradebot.paper_rank.same_shares). The candidate list only proposes;
the prices decide. A stock with no matching candidate is left out,
and the paper bot skips it (and says so).

The result goes to universes/sp500_2016_tickers_today.csv. The paper bot
checks the prices again before every buy, so a rename after this file was
written is caught, not traded blindly.
"""
from __future__ import annotations

import sqlite3
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tradebot.config import load_config, load_secrets  # noqa: E402
from tradebot.modeldata import fetch_bars  # noqa: E402
from tradebot.paper_rank import same_shares  # noqa: E402

OUT = ROOT / "universes" / "sp500_2016_tickers_today.csv"

# Later names to try, from public records of each company's ticker changes. Proposals only:
# a row is written only when the prices match.
LATER_NAMES = {
    "ABC": ["COR"], "ACE": ["CB"], "ADS": ["BFH"], "ANTM": ["ELV"], "BBT": ["TFC"], "BK": ["BNY"], "BLL": ["BALL"],
    "CBG": ["CBRE"], "CCE": ["CCEP"], "CHK": ["EXE"], "COH": ["TPR"], "CTL": ["LUMN"], "DOW": ["DD"],
    "DPS": ["KDP"], "FB": ["META"], "GPS": ["GAP"], "HCN": ["WELL"], "HCP": ["DOC", "PEAK"],
    "HRS": ["LHX"], "IR": ["TT"], "JEC": ["J"], "KORS": ["CPRI"], "LUK": ["JEF"], "MHFI": ["SPGI"],
    "MMC": ["MRSH"], "PCLN": ["BKNG"], "PKI": ["RVTY"], "SYMC": ["GEN", "NLOK"], "TMK": ["GL"],
    "UTX": ["RTX"], "WRK": ["SW"], "WYN": ["TNL", "WYND"],
}


def main() -> None:
    cfg, secrets = load_config(), load_secrets()
    conn = sqlite3.connect(cfg["model"]["prices_path"])
    last_day = conn.execute("SELECT MAX(date) FROM prices").fetchone()[0]
    start = (pd.Timestamp(last_day) - pd.Timedelta(days=14)).strftime("%Y-%m-%d")
    ours = pd.read_sql_query("SELECT symbol, date, close FROM prices WHERE date >= ?", conn, params=(start,))
    ours = ours.pivot(index="date", columns="symbol", values="close")
    active = sorted(ours.columns[ours.loc[last_day].notna()])
    print(f"{len(active)} stocks have a bar on {last_day}, the model database's latest day.")

    candidates = {sym: [sym, *LATER_NAMES.get(sym, [])] for sym in active}
    tickers = sorted({t for names in candidates.values() for t in names})
    bars = fetch_bars(tickers, start, secrets["alpaca_key"], secrets["alpaca_secret"], asof=None)
    theirs = bars.pivot(index="date", columns="symbol", values="close")

    rows, unmatched = [], []
    for sym, names in candidates.items():
        match = next((t for t in names if t in theirs and same_shares(ours[sym], theirs[t])), None)
        if match is None:
            seen = ", ".join(f"{t} {theirs[t].dropna().iloc[-1]:.2f}" for t in names
                             if t in theirs and theirs[t].notna().any()) or "no bar"
            unmatched.append(f"{sym} (model {ours.at[last_day, sym]:.2f}; {seen})")
        else:
            rows.append((sym, match))
    renamed = [(s, t) for s, t in rows if s != t]
    header = [
        "# Today's ticker for each 2015 ticker in sp500_2016.txt that still trades, for sending orders.",
        f"# Checked {date.today().isoformat()} on closes up to {last_day}: Alpaca's closes under `today`",
        "# (asked without asof) move exactly like the model's closes for `symbol` (paper_rank.same_shares).",
        "# Rebuild with: python scripts/build_tickers_today.py",
    ]
    table = pd.DataFrame(rows, columns=["symbol", "today"])
    OUT.write_text("\n".join(header) + "\n" + table.to_csv(index=False, lineterminator="\n"), encoding="utf-8")
    print(f"Wrote {OUT.relative_to(ROOT)}: {len(rows)} stocks, {len(renamed)} under a new ticker: "
          + ", ".join(f"{s}->{t}" for s, t in renamed))
    if unmatched:
        print(f"No matching ticker for {len(unmatched)} (the paper bot will skip them):")
        for line in unmatched:
            print(f"  {line}")


if __name__ == "__main__":
    main()
