"""
Prediction track record.

Every prediction is saved to predictions.db (SQLite, local, gitignored) at the
time it is made. Later, results are pulled from the free football-data.co.uk
season file, matched to saved predictions, and scored against the market and
the Elo model on the same fixtures.

    python track.py list      # show saved predictions
    python track.py update    # download latest results, then settle
    python track.py report    # score settled predictions
"""
import datetime as dt
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DB = ROOT / "predictions.db"
FOOTBALL_DB = ROOT / "football.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    home TEXT NOT NULL, away TEXT NOT NULL, fixture_date TEXT NOT NULL,
    model TEXT, news_enabled INTEGER,
    p_home REAL, p_draw REAL, p_away REAL, confidence TEXT,
    mkt_home REAL, mkt_draw REAL, mkt_away REAL,
    elo_home REAL, elo_draw REAL, elo_away REAL,
    key_factors TEXT, team_news TEXT, rationale TEXT, caveats TEXT, sources TEXT,
    outcome TEXT, home_goals INTEGER, away_goals INTEGER, settled_at TEXT
)
"""


def _conn():
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    c.execute(SCHEMA)
    return c


def save_prediction(home, away, fixture_date, result, news_enabled):
    """Store one run_prediction() result. Returns the new row id."""
    p = result["prediction"]
    mk = result["results"].get("get_market_odds", {})
    el = result["results"].get("get_elo_prediction", {})
    has_mkt, has_elo = "p_home" in mk, "p_home" in el
    with _conn() as c:
        cur = c.execute(
            """INSERT INTO predictions (created_at, home, away, fixture_date, model, news_enabled,
               p_home, p_draw, p_away, confidence, mkt_home, mkt_draw, mkt_away,
               elo_home, elo_draw, elo_away, key_factors, team_news, rationale, caveats, sources)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (dt.datetime.now().isoformat(timespec="seconds"), home, away, fixture_date,
             result["model"], int(bool(news_enabled)),
             p.home_win_prob, p.draw_prob, p.away_win_prob, p.confidence,
             mk.get("p_home") if has_mkt else None, mk.get("p_draw") if has_mkt else None,
             mk.get("p_away") if has_mkt else None,
             el.get("p_home") if has_elo else None, el.get("p_draw") if has_elo else None,
             el.get("p_away") if has_elo else None,
             json.dumps(p.key_factors), json.dumps(p.team_news), p.rationale, p.caveats,
             json.dumps(result["news_sources"])))
        return cur.lastrowid


def load_predictions() -> pd.DataFrame:
    with _conn() as c:
        return pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC", c)


# --------------------------------------------------------------------------- results

def _season_code(today: dt.date) -> str:
    y = today.year if today.month >= 7 else today.year - 1
    return f"{y % 100:02d}{(y + 1) % 100:02d}"


def download_latest_results() -> str:
    """Replace the current season's CSV with the latest from football-data.co.uk and
    rebuild football.db. Returns a short status string."""
    code = _season_code(dt.date.today())
    url = f"https://www.football-data.co.uk/mmz4281/{code}/E0.csv"
    dest = ROOT / "data" / f"E0_{code}.csv"
    with urllib.request.urlopen(url, timeout=30) as r:
        body = r.read()
    if b"HomeTeam" not in body[:2000]:
        raise RuntimeError("Downloaded file does not look like a results CSV; not replacing data.")
    with tempfile.NamedTemporaryFile(delete=False, dir=dest.parent, suffix=".tmp") as t:
        t.write(body)
    os.replace(t.name, dest)
    subprocess.run([sys.executable, str(ROOT / "explore.py")], cwd=ROOT, check=True,
                   capture_output=True, text=True)
    return f"updated {dest.name} ({len(body) // 1024} KB) and rebuilt football.db"


def _match_results():
    import duckdb
    con = duckdb.connect(str(FOOTBALL_DB), read_only=True)
    try:
        return con.execute(
            "SELECT strftime(Date, '%Y-%m-%d') AS d, HomeTeam, AwayTeam, FTHG, FTAG, FTR FROM matches"
        ).df()
    finally:
        con.close()


def settle() -> int:
    """Fill in outcomes for saved predictions whose match is now in football.db."""
    res = _match_results()
    lookup = {(r.HomeTeam, r.AwayTeam): [] for r in res.itertuples()}
    for r in res.itertuples():
        lookup[(r.HomeTeam, r.AwayTeam)].append(r)
    n = 0
    with _conn() as c:
        for row in c.execute("SELECT id, home, away, fixture_date FROM predictions "
                             "WHERE outcome IS NULL").fetchall():
            want = dt.date.fromisoformat(row["fixture_date"])
            for m in lookup.get((row["home"], row["away"]), []):
                if abs((dt.date.fromisoformat(m.d) - want).days) <= 1:
                    c.execute("UPDATE predictions SET outcome=?, home_goals=?, away_goals=?, "
                              "settled_at=? WHERE id=?",
                              (m.FTR, int(m.FTHG), int(m.FTAG),
                               dt.datetime.now().isoformat(timespec="seconds"), row["id"]))
                    n += 1
                    break
    return n


def update() -> str:
    msg = download_latest_results()
    return f"{msg}; settled {settle()} prediction(s)"


# --------------------------------------------------------------------------- scoring

def _ll(P, y):
    P = np.clip(np.asarray(P, float), 1e-15, 1)
    P = P / P.sum(axis=1, keepdims=True)
    return float(-np.mean(np.log(P[np.arange(len(y)), y])))


def _brier(P, y):
    return float(np.mean(np.sum((np.asarray(P) - np.eye(3)[y]) ** 2, axis=1)))


def settled_latest() -> pd.DataFrame:
    """One row per fixture: the latest prediction made on or before the match date."""
    df = load_predictions()
    df = df[df["outcome"].notna()].copy()
    if df.empty:
        return df
    df = df[df["created_at"].str[:10] <= df["fixture_date"]]
    df = df.sort_values("created_at").groupby(["home", "away", "fixture_date"]).tail(1)
    df["y"] = df["outcome"].map({"H": 0, "D": 1, "A": 2})
    return df.sort_values("fixture_date")


def scorecard() -> dict:
    """Agent vs market vs Elo on the same settled fixtures (those that have all three)."""
    df = settled_latest()
    out = {"settled": len(df), "scored": 0, "rows": df}
    if df.empty:
        return out
    cols = {"agent": ["p_home", "p_draw", "p_away"],
            "market": ["mkt_home", "mkt_draw", "mkt_away"],
            "elo": ["elo_home", "elo_draw", "elo_away"]}
    full = df.dropna(subset=sum(cols.values(), []))
    out["scored"] = len(full)
    if len(full):
        y = full["y"].astype(int).values
        out["metrics"] = {
            name: {"log_loss": _ll(full[c].values, y), "brier": _brier(full[c].values, y),
                   "accuracy": float((full[c].values.argmax(axis=1) == y).mean())}
            for name, c in cols.items()}
        out["full"] = full
    only_agent = df[["p_home", "p_draw", "p_away"]].dropna()
    if len(only_agent):
        yy = df.loc[only_agent.index, "y"].astype(int).values
        out["agent_all"] = {"n": len(only_agent), "log_loss": _ll(only_agent.values, yy),
                            "accuracy": float((only_agent.values.argmax(axis=1) == yy).mean())}
    return out


def print_report():
    sc = scorecard()
    total = len(load_predictions())
    print(f"{total} predictions saved, {sc['settled']} settled "
          f"({sc['scored']} with agent, market and Elo all available)\n")
    if sc["scored"]:
        print(f"{'':<8}{'log loss':>10}{'brier':>9}{'accuracy':>10}")
        for name, m in sc["metrics"].items():
            print(f"{name:<8}{m['log_loss']:>10.4f}{m['brier']:>9.4f}{m['accuracy']:>10.0%}")
        print("\nLower log loss/Brier is better. A random guess scores 1.0986 log loss.")
        if sc["scored"] < 30:
            print(f"\nOnly {sc['scored']} fixtures so far; differences this small are mostly "
                  "noise. Judge after 100+ settled predictions.")
    elif sc["settled"]:
        print("Settled predictions exist, but none have market + Elo data to compare against.")
    else:
        print("Nothing settled yet. Run `python track.py update` after matches have been played.")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "update":
        print(update())
    elif cmd == "list":
        d = load_predictions()
        cols = ["id", "created_at", "home", "away", "fixture_date", "p_home", "p_draw", "p_away",
                "confidence", "outcome"]
        print(d[cols].to_string(index=False) if len(d) else "No predictions saved yet.")
    elif cmd == "report":
        print_report()
    else:
        print(__doc__)
