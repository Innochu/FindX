"""
Does adding shots / corners form to Elo close the gap to the market?

    python features.py

Design (fixed before looking at results, to avoid tuning our way to a flattering answer):
  * Elo expectation per game from elo.elo_expectations (k=25, home_adv=40).
  * Rolling team form from PAST games only: exponentially weighted averages
    (fixed decay, half-life ~6 games) of net shots-on-target, net shots,
    net corners and net goals (for minus against), home and away games pooled.
  * Multinomial logistic regression, refit at every season boundary on all
    earlier games only (walk-forward), predicting the next season block.
  * Scored 3-way on the held-out games that have Pinnacle closing odds, against
    the market and Elo-only variants, with paired uncertainty on the differences.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import elo
from harness import df, log_loss3, brier3

SPLIT = np.datetime64("2022-07-01")
MIN_TRAIN = 100
ALPHA = 1 - 0.5 ** (1 / 6)  # EWMA weight giving a ~6-game half-life
MIN_GAMES = 5               # form features need this many prior games per team

dates = df["Date"].values
y3 = df["result3"].values
n = len(df)

# ---- Elo expectation (pre-match) ----------------------------------------------------
exp_h, _ = elo.elo_expectations(df, k=elo.TUNED_K, home_adv=elo.TUNED_HOME_ADV)
exp_h = np.clip(exp_h, 1e-4, 1 - 1e-4)
logit = np.log(exp_h / (1 - exp_h))

# ---- rolling form features (strictly pre-match) --------------------------------------
# per-team metrics: [sot_for, sot_against, shots_for, shots_against,
#                    corners_for, corners_against, goals_for, goals_against]
state = {}


def net(vec):  # for - against, for sot / shots / corners / goals
    return np.array([vec[0] - vec[1], vec[2] - vec[3], vec[4] - vec[5], vec[6] - vec[7]])


form = np.zeros((n, 4))
for i, r in enumerate(df.itertuples(index=False)):
    h, a = r.HomeTeam, r.AwayTeam
    sh, sa = state.get(h), state.get(a)
    if sh and sa and sh["n"] >= MIN_GAMES and sa["n"] >= MIN_GAMES:
        form[i] = net(sh["v"]) - net(sa["v"])
    # after the match, update both teams' form
    hv = np.array([r.HST, r.AST, r.HS, r.AS, r.HC, r.AC, r.FTHG, r.FTAG], float)
    av = np.array([r.AST, r.HST, r.AS, r.HS, r.AC, r.HC, r.FTAG, r.FTHG], float)
    for team, v in ((h, hv), (a, av)):
        s = state.setdefault(team, {"n": 0, "v": v.copy()})
        if s["n"] > 0:
            s["v"] = (1 - ALPHA) * s["v"] + ALPHA * v
        s["n"] += 1

FORM_NAMES = ["sot_diff", "shots_diff", "corners_diff", "goals_diff"]
X_elo = np.column_stack([logit, np.abs(logit)])
X_full = np.column_stack([X_elo, form])


def walk_forward(X, C=1.0):
    """Predict each season block from a model fit on all earlier games."""
    P = np.full((n, 3), np.nan)
    start_years = sorted({int(str(d)[:4]) for d in dates[dates >= SPLIT]})
    for y in start_years:
        lo = max(np.datetime64(f"{y}-07-01"), SPLIT)
        hi = np.datetime64(f"{y + 1}-07-01")
        train = np.arange(n) < np.searchsorted(dates, lo)
        train &= np.arange(n) >= MIN_TRAIN
        test = (dates >= lo) & (dates < hi)
        if test.sum() == 0:
            continue
        model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))
        model.fit(X[train], y3[train])
        P[test] = model.predict_proba(X[test])
    return P


P_elo_lr = walk_forward(X_elo)
P_full = walk_forward(X_full)

# ---- score on held-out games that have market odds -----------------------------------
hold = dates >= SPLIT
has_odds = df[["PSCH", "PSCD", "PSCA"]].notna().all(axis=1).values
common = hold & has_odds
inv = 1 / df.loc[common, ["PSCH", "PSCD", "PSCA"]].values
P_mkt = inv / inv.sum(axis=1, keepdims=True)
yc = y3[common]

models = {
    "Elo (original draw model)": elo.three_way(exp_h[common], 0.0, 0.28),
    "Elo (retuned draw model)": elo.three_way(exp_h[common], 0.08, 0.20),
    "Elo, recalibrated (LR)": P_elo_lr[common],
    "Elo + shots/corners form": P_full[common],
    "Pinnacle closing line": P_mkt,
}


def per_game_loss(P):
    P = np.clip(P, 1e-15, 1)
    P = P / P.sum(axis=1, keepdims=True)
    return -np.log(P[np.arange(len(yc)), yc])


print(f"{common.sum()} held-out games with market odds (identical for every row)\n")
print(f"{'model':<28}{'3-way LL':>10}{'Brier':>9}{'accuracy':>10}")
for name, P in models.items():
    print(f"{name:<28}{log_loss3(P, yc):>10.4f}{brier3(P, yc):>9.4f}{(P.argmax(1) == yc).mean():>10.1%}")


def diff(a, b, label):
    d = per_game_loss(models[a]) - per_game_loss(models[b])
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    verdict = "clearly better" if m + 1.96 * se < 0 else "clearly worse" if m - 1.96 * se > 0 else "no clear difference"
    print(f"  {label:<50} {m:+.4f} ± {1.96 * se:.4f}  ({verdict})")


print("\nPaired log-loss difference (negative = first model better; ± is a 95% interval):")
diff("Elo + shots/corners form", "Elo, recalibrated (LR)", "form features vs Elo alone (same model class)")
diff("Elo + shots/corners form", "Elo (retuned draw model)", "form model vs current Elo")
diff("Elo + shots/corners form", "Pinnacle closing line", "form model vs market")
diff("Elo (retuned draw model)", "Pinnacle closing line", "current Elo vs market")

# ---- what did the model learn? (fit on everything before the last season) ---------------
train = (np.arange(n) >= MIN_TRAIN) & (dates < np.datetime64("2025-07-01"))
m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_full[train], y3[train])
coef = pd.DataFrame(m[-1].coef_, index=["home", "draw", "away"],
                    columns=["elo_logit", "abs_elo_logit"] + FORM_NAMES).round(2)
print("\nStandardised coefficients (home / draw / away rows; larger magnitude = more influence):")
print(coef.to_string())
