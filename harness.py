import duckdb
import numpy as np
import pandas as pd

from leagues import LEAGUES

con = duckdb.connect("football.db", read_only=True)  # read-only: several predictions can load it at once

all_df = con.execute("""
    SELECT Div, Date, HomeTeam, AwayTeam, FTR,
           FTHG, FTAG,
           HS, "AS", HST, AST, HC, AC,
           PSCH, PSCD, PSCA
    FROM matches
    ORDER BY Date
""").df()

con.close()  # df is all anyone needs; don't keep football.db locked for writers

# label: 1 if home win, else 0
all_df["home_win"] = (all_df["FTR"] == "H").astype(int)

# The model experiments and their published figures are Premier League only.
df = all_df[all_df["Div"] == "E0"].reset_index(drop=True)


def matches(league: str) -> pd.DataFrame:
    """Every past match in one league (a code from leagues.py), oldest first."""
    return all_df[all_df["Div"] == LEAGUES[league]["fd"]].reset_index(drop=True)


def baseline_predict(home, away, date, history):
    """Constant: the home-win rate observed in history."""
    if len(history) == 0:
        return 0.45
    return history["home_win"].mean()


def walk_forward(df, predict_fn, min_train=100):
    """Predict each game using only games strictly before it."""
    preds, actuals = [], []
    for i in range(min_train, len(df)):
        history = df.iloc[:i]
        row = df.iloc[i]
        p = predict_fn(row["HomeTeam"], row["AwayTeam"], row["Date"], history)
        preds.append(p)
        actuals.append(row["home_win"])
    return np.array(preds), np.array(actuals)


def log_loss(p, y, eps=1e-15):
    p = np.clip(p, eps, 1 - eps)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def brier(p, y):
    return np.mean((p - y) ** 2)


# --- three-way (home / draw / away) scoring -------------------------------
# P is an (n, 3) array of probabilities [home, draw, away]; y3 holds 0/1/2.
df["result3"] = df["FTR"].map({"H": 0, "D": 1, "A": 2})


def log_loss3(P, y3, eps=1e-15):
    P = np.clip(np.asarray(P, dtype=float), eps, 1)
    P = P / P.sum(axis=1, keepdims=True)
    return -np.mean(np.log(P[np.arange(len(y3)), y3]))


def brier3(P, y3):
    return np.mean(np.sum((np.asarray(P) - np.eye(3)[y3]) ** 2, axis=1))


def reliability(p, y, bins=5):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        if m.sum() == 0:
            continue
        rows.append({
            "bucket": f"{edges[b]:.2f}-{edges[b+1]:.2f}",
            "n": int(m.sum()),
            "predicted": round(float(p[m].mean()), 3),
            "actual": round(float(y[m].mean()), 3),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p, y = walk_forward(df, baseline_predict)
    print(f"n games evaluated: {len(p)}")
    print(f"base rate (actual): {y.mean():.3f}")
    print(f"log loss: {log_loss(p, y):.4f}")
    print(f"brier:    {brier(p, y):.4f}")
    print()
    print(reliability(p, y).to_string(index=False))