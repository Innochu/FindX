"""
Prediction track record.

Every prediction is saved to predictions.db (SQLite, local, gitignored) at the
time it is made. Later, results are pulled from the free football-data.co.uk
season file, matched to saved predictions, and scored against the market and
the Elo model on the same fixtures.

    python track.py list      # one row per fixture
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

import goals
import pandas as pd

from leagues import LEAGUES
from team_names import display, league_of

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
    outcome TEXT, home_goals INTEGER, away_goals INTEGER, settled_at TEXT,
    result_source TEXT,
    exp_home_goals REAL, exp_away_goals REAL,
    bet_odds TEXT
)
"""


def _conn():
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    c.execute(SCHEMA)
    cols = [r[1] for r in c.execute("PRAGMA table_info(predictions)")]
    for col, typ in (("result_source", "TEXT"), ("exp_home_goals", "REAL"), ("exp_away_goals", "REAL"),
                     ("bet_odds", "TEXT")):
        if col not in cols:  # databases created before these columns existed
            c.execute(f"ALTER TABLE predictions ADD COLUMN {col} {typ}")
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
               elo_home, elo_draw, elo_away, key_factors, team_news, rationale, caveats, sources,
               exp_home_goals, exp_away_goals, bet_odds)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (dt.datetime.now().isoformat(timespec="seconds"), home, away, fixture_date,
             result["model"], int(bool(news_enabled)),
             p.home_win_prob, p.draw_prob, p.away_win_prob, p.confidence,
             mk.get("p_home") if has_mkt else None, mk.get("p_draw") if has_mkt else None,
             mk.get("p_away") if has_mkt else None,
             el.get("p_home") if has_elo else None, el.get("p_draw") if has_elo else None,
             el.get("p_away") if has_elo else None,
             json.dumps(p.key_factors), json.dumps(p.team_news), p.rationale, p.caveats,
             json.dumps(result["news_sources"]), p.expected_home_goals, p.expected_away_goals,
             json.dumps(result.get("bet_odds")) if result.get("bet_odds") else None))
        return cur.lastrowid


def save_bet_odds(prediction_id: int, snapshot: dict) -> None:
    with _conn() as c:
        c.execute("UPDATE predictions SET bet_odds=? WHERE id=?", (json.dumps(snapshot), prediction_id))


_FOLLOWUPS = """
CREATE TABLE IF NOT EXISTS followups (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    question TEXT NOT NULL, answer TEXT NOT NULL, sources TEXT
)
"""


def save_followup(prediction_id: int, question: str, answer: str, sources: list) -> None:
    with _conn() as c:
        c.execute(_FOLLOWUPS)
        c.execute("INSERT INTO followups (prediction_id, created_at, question, answer, sources) VALUES (?,?,?,?,?)",
                  (prediction_id, dt.datetime.now().isoformat(timespec="seconds"), question, answer,
                   json.dumps(sources)))


def followups(prediction_id: int) -> list:
    """Questions already asked about a prediction, oldest first."""
    with _conn() as c:
        c.execute(_FOLLOWUPS)
        rows = c.execute("SELECT question, answer, sources, created_at FROM followups WHERE prediction_id=? "
                         "ORDER BY id", (prediction_id,)).fetchall()
    return [{"question": r["question"], "answer": r["answer"], "sources": json.loads(r["sources"] or "[]"),
             "created_at": r["created_at"]} for r in rows]


def load_predictions() -> pd.DataFrame:
    with _conn() as c:
        return pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC", c)


# --------------------------------------------------------------------------- results

def _season_code(today: dt.date) -> str:
    y = today.year if today.month >= 7 else today.year - 1
    return f"{y % 100:02d}{(y + 1) % 100:02d}"


def download_latest_results() -> str:
    """Replace each league's current-season CSV with the latest from football-data.co.uk and
    rebuild football.db. Returns a short status string."""
    season = _season_code(dt.date.today())
    updated, failed = [], []
    for league in LEAGUES.values():
        url = f"https://www.football-data.co.uk/mmz4281/{season}/{league['fd']}.csv"
        dest = ROOT / "data" / f"{league['fd']}_{season}.csv"
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                body = r.read()
            if b"HomeTeam" not in body[:2000]:
                raise RuntimeError("not a results CSV; keeping the old file")
            with tempfile.NamedTemporaryFile(delete=False, dir=dest.parent, suffix=".tmp") as t:
                t.write(body)
            os.replace(t.name, dest)
            updated.append(league["name"])
        except Exception as e:  # noqa: BLE001 - one league failing must not block the others
            failed.append(f"{league['name']} ({e})")
    if not updated:
        raise RuntimeError("could not download results: " + "; ".join(failed))
    subprocess.run([sys.executable, str(ROOT / "explore.py")], cwd=ROOT, check=True,
                   capture_output=True, text=True)
    msg = f"updated results for {len(updated)} leagues and rebuilt football.db"
    return msg + (f" (not updated: {'; '.join(failed)})" if failed else "")


def _match_results():
    """Every past result, with its league's football-data code in Div."""
    import duckdb
    con = duckdb.connect(str(FOOTBALL_DB), read_only=True)
    try:
        return con.execute(
            "SELECT Div, strftime(Date, '%Y-%m-%d') AS d, HomeTeam, AwayTeam, FTHG, FTAG, FTR FROM matches"
        ).df()
    finally:
        con.close()


ESPN_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/{code}/scoreboard"


def _outcome(hg: int, ag: int) -> str:
    return "H" if hg > ag else "A" if hg < ag else "D"


def fetch_espn_results(days, league: str = "ENG") -> list:
    """
    Finished matches in one league on the given dates from ESPN's public (unofficial)
    scoreboard feed, one request per date (the feed rejects date ranges). Only matches
    marked full time are returned.
    """
    from team_names import resolve_db_name
    out = []
    for day in sorted(set(days)):
        url = f"{ESPN_URL.format(code=LEAGUES[league]['espn'])}?dates={day:%Y%m%d}"
        with urllib.request.urlopen(url, timeout=20) as r:
            data = json.loads(r.read())
        for ev in data.get("events", []):
            comp = ev["competitions"][0]
            if not comp["status"]["type"].get("completed"):
                continue
            side = {c["homeAway"]: c for c in comp["competitors"]}
            h = resolve_db_name(side["home"]["team"]["displayName"])
            a = resolve_db_name(side["away"]["team"]["displayName"])
            if not (h and a):
                continue
            out.append({"date": ev["date"][:10], "home": h, "away": a,
                        "hg": int(side["home"]["score"]), "ag": int(side["away"]["score"])})
    return out


def _apply(c, row_id, hg, ag, source):
    c.execute("UPDATE predictions SET outcome=?, home_goals=?, away_goals=?, settled_at=?, "
              "result_source=? WHERE id=?",
              (_outcome(hg, ag), hg, ag, dt.datetime.now().isoformat(timespec="seconds"),
               source, row_id))


def settle() -> dict:
    """
    Settle predictions in two passes. football-data.co.uk (authoritative, but updated
    with a delay) goes first and also overwrites any result an earlier ESPN fallback
    recorded. Remaining unsettled predictions whose match date has passed are then
    checked against ESPN. Returns counts and any problem with the fallback.
    """
    counts = {"football-data": 0, "espn": 0, "fallback_error": None}
    res = _match_results()
    lookup = {}
    for r in res.itertuples():
        lookup.setdefault((r.HomeTeam, r.AwayTeam), []).append(r)
    with _conn() as c:
        pending = c.execute("SELECT id, home, away, fixture_date, result_source FROM predictions "
                            "WHERE outcome IS NULL OR result_source = 'espn'").fetchall()
        for row in pending:
            want = dt.date.fromisoformat(row["fixture_date"])
            for m in lookup.get((row["home"], row["away"]), []):
                if abs((dt.date.fromisoformat(m.d) - want).days) <= 1:
                    _apply(c, row["id"], int(m.FTHG), int(m.FTAG), "football-data")
                    counts["football-data"] += 1
                    break

        today = dt.date.today()
        todo = c.execute("SELECT id, home, away, fixture_date FROM predictions "
                         "WHERE outcome IS NULL AND fixture_date <= ?", (today.isoformat(),)).fetchall()
        if todo:
            finished = []
            for league in sorted({league_of(r["home"]) for r in todo} - {None}):
                dates = {dt.date.fromisoformat(r["fixture_date"]) for r in todo if league_of(r["home"]) == league}
                dates |= {d + dt.timedelta(days=1) for d in dates}  # late kickoffs / time zones
                try:
                    finished += fetch_espn_results(sorted(dates, reverse=True)[:20], league)
                except Exception as e:  # fallback is best-effort; never break the update
                    counts["fallback_error"] = str(e)
            for row in todo:
                want = dt.date.fromisoformat(row["fixture_date"])
                for m in finished:
                    if (m["home"], m["away"]) == (row["home"], row["away"]) and \
                            abs((dt.date.fromisoformat(m["date"]) - want).days) <= 1:
                        _apply(c, row["id"], m["hg"], m["ag"], "espn")
                        counts["espn"] += 1
                        break
    return counts


def update() -> str:
    msg = download_latest_results()
    n = settle()
    parts = [f"settled {n['football-data']} from football-data.co.uk, {n['espn']} from ESPN (fallback)"]
    if n["fallback_error"]:
        parts.append(f"ESPN fallback unavailable: {n['fallback_error']}")
    return f"{msg}; " + "; ".join(parts)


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
    g = df.dropna(subset=["exp_home_goals", "exp_away_goals", "home_goals", "away_goals"])
    if len(g):
        actual = (g["home_goals"] + g["away_goals"]).values
        pred = (g["exp_home_goals"] + g["exp_away_goals"]).values
        hist = _match_results()
        by_div = (hist["FTHG"] + hist["FTAG"]).groupby(hist["Div"]).mean()  # each league's own average
        base = g["home"].map(lambda t: by_div[LEAGUES[league_of(t) or "ENG"]["fd"]]).values
        out["goals"] = {"n": len(g), "mae_total": float(np.mean(np.abs(pred - actual))),
                        "baseline_mae_total": float(np.mean(np.abs(base - actual))),
                        "mean_predicted_total": float(pred.mean()), "mean_actual_total": float(actual.mean())}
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
        if "goals" in sc:
            g = sc["goals"]
            print(f"\nTotal goals ({g['n']} games): agent off by {g['mae_total']:.2f} on average; "
                  f"always guessing the league average would be off by {g['baseline_mae_total']:.2f}.")
    elif sc["settled"]:
        print("Settled predictions exist, but none have market + Elo data to compare against.")
    else:
        print("Nothing settled yet. Run `python track.py update` after matches have been played.")


def _hda(a, b, c):
    return " / ".join("–" if pd.isna(x) else f"{100 * x:.0f}%" for x in (a, b, c))


def latest_runs() -> pd.DataFrame:
    """One raw row per fixture (its latest run), newest fixture first. Row order matches
    fixture_view(), so a row picked in the displayed table maps straight back to this."""
    df = load_predictions()
    if df.empty:
        return df
    df = df.sort_values("created_at").groupby(["home", "away", "fixture_date"]).tail(1)
    return df.sort_values(["fixture_date", "created_at"], ascending=[False, False]).reset_index(drop=True)


def find_prediction(home: str, away: str, date: str, runs: pd.DataFrame = None):
    """The saved prediction for this fixture, or None. A day either side is accepted
    because kickoff dates can differ by time zone between the odds feed and a manual date."""
    runs = latest_runs() if runs is None else runs
    if runs.empty:
        return None
    want = dt.date.fromisoformat(date)
    for r in runs.itertuples():
        if r.home == home and r.away == away and \
                abs((dt.date.fromisoformat(r.fixture_date) - want).days) <= 1:
            return runs.loc[r.Index]
    return None


def _whole(x: float) -> int:
    """Round half up (Python's round() sends 2.5 to 2)."""
    return int(x + 0.5)


def fixture_view() -> pd.DataFrame:
    """
    Display table: exactly one row per fixture (its latest run). Earlier runs of the
    same fixture stay in the database but are never shown or scored.
    Probabilities read Home / Draw / Away.
    """
    df = latest_runs()
    if df.empty:
        return df

    def result(r):
        if pd.isna(r["outcome"]):
            return "Pending"
        return f"{int(r['home_goals'])}-{int(r['away_goals'])}"

    view = pd.DataFrame({
        "Date": df["fixture_date"],
        "League": [LEAGUES[league_of(t) or "ENG"]["name"] for t in df["home"]],
        "Match": df["home"].map(display) + " v " + df["away"].map(display),
        "Agent (H / D / A)": [_hda(*r) for r in df[["p_home", "p_draw", "p_away"]].values],
        "Likely goals (H–A)": [("–" if pd.isna(h) else f"{_whole(h)} – {_whole(a)}")
                        for h, a in zip(df["exp_home_goals"], df["exp_away_goals"])],
        "Goals: at least": [("–" if pd.isna(h) else f"{goals.min_goals(h, a)[0]}+")
                            for h, a in zip(df["exp_home_goals"], df["exp_away_goals"])],
        "Chance": [("–" if pd.isna(h) else f"{100 * goals.min_goals(h, a)[1]:.0f}%")
                   for h, a in zip(df["exp_home_goals"], df["exp_away_goals"])],
        "Result": df.apply(result, axis=1),
        "Goals correct?": [("–" if (pd.isna(h) or pd.isna(hg)) else
                          ("✅" if hg + ag >= goals.min_goals(h, a)[0] else "❌"))
                         for h, a, hg, ag in zip(df["exp_home_goals"], df["exp_away_goals"],
                                                 df["home_goals"], df["away_goals"])],
        "News": df["news_enabled"].map({1: "On", 0: "Off"}),
        "Confidence": df["confidence"],
    })
    return view.reset_index(drop=True)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows console: allow check marks etc.
    cmd = sys.argv[1] if len(sys.argv) > 1 else "report"
    if cmd == "update":
        print(update())
    elif cmd == "list":
        v = fixture_view()
        print(v.to_string(index=False) if len(v) else "No predictions saved yet.")
    elif cmd == "report":
        print_report()
    else:
        print(__doc__)
