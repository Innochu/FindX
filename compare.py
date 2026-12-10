"""
Apples-to-apples comparison of Elo (old and retuned draw model) against the
Pinnacle closing line, scored on exactly the same games, three-way.

    python compare.py

1. Replays Elo once (k, home_adv fixed at elo.py's tuned values).
2. Tunes only the draw model (draw_floor, draw_scale) on 3-way log loss over
   the tuning window (before 2022-07-01), using no odds data.
3. Scores Elo-old, Elo-retuned and the market on the held-out games that have
   market odds, so all three see identical matches.
"""
import numpy as np

import elo
from harness import df, log_loss, brier, log_loss3, brier3, reliability

SPLIT = np.datetime64("2022-07-01")
MIN_TRAIN = 100
OLD = dict(draw_floor=0.0, draw_scale=0.28)  # the original draw model

dates = df["Date"].values
y3 = df["result3"].values
tune = (dates >= dates[MIN_TRAIN]) & (dates < SPLIT)
hold = dates >= SPLIT

exp_h, _ = elo.elo_expectations(df, k=elo.TUNED_K, home_adv=elo.TUNED_HOME_ADV)

# --- tune the draw model on the tuning window only -------------------------
best = None
for floor in np.arange(0.0, 0.2201, 0.02):
    for scale in np.arange(0.0, 0.5201, 0.04):
        ll = log_loss3(elo.three_way(exp_h[tune], floor, scale), y3[tune])
        if best is None or ll < best[0]:
            best = (ll, round(float(floor), 2), round(float(scale), 2))
ll_tune, floor, scale = best
NEW = dict(draw_floor=floor, draw_scale=scale)
old_tune_ll = log_loss3(elo.three_way(exp_h[tune], **OLD), y3[tune])
print(f"tuning window ({tune.sum()} games), 3-way log loss: "
      f"old draw model {old_tune_ll:.4f} -> retuned {ll_tune:.4f}")
print(f"retuned draw model: draw_floor={floor}  draw_scale={scale}\n")

# --- market probabilities (proportional de-vig) ----------------------------
has_odds = df[["PSCH", "PSCD", "PSCA"]].notna().all(axis=1).values
common = hold & has_odds
inv = 1 / df.loc[common, ["PSCH", "PSCD", "PSCA"]].values
P_mkt = inv / inv.sum(axis=1, keepdims=True)

P_old = elo.three_way(exp_h[common], **OLD)
P_new = elo.three_way(exp_h[common], **NEW)
yc = y3[common]
print(f"held-out games: {hold.sum()}   with market odds (scored below): {common.sum()}"
      f"   without: {(hold & ~has_odds).sum()}\n")


def row(name, P):
    return (f"{name:<22} 3-way LL {log_loss3(P, yc):.4f}  Brier {brier3(P, yc):.4f}  |  "
            f"home-win LL {log_loss(P[:, 0], (yc == 0).astype(int)):.4f}  "
            f"mean P(draw) {P[:, 1].mean():.3f}")


print(f"SAME {common.sum()} GAMES, all three models")
print(row("Elo, old draw model", P_old))
print(row("Elo, retuned draw", P_new))
print(row("Pinnacle closing line", P_mkt))
print(f"\nactual draw rate on these games: {(yc == 1).mean():.3f}")

# --- does retuning help on every held-out game, not just those with odds? ---
a = log_loss3(elo.three_way(exp_h[hold], **OLD), y3[hold])
b = log_loss3(elo.three_way(exp_h[hold], **NEW), y3[hold])
print(f"\nAll {hold.sum()} held-out games (Elo only): old {a:.4f} -> retuned {b:.4f}")

print("\nDraw calibration, retuned Elo (predicted vs actual draw rate by bucket):")
pd_ = P_new[:, 1]
edges = np.quantile(pd_, [0, 1 / 3, 2 / 3, 1])
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (pd_ >= lo) & (pd_ <= hi)
    print(f"  P(draw) {lo:.3f}-{hi:.3f}  n={m.sum():4d}  predicted {pd_[m].mean():.3f}  actual {(yc[m] == 1).mean():.3f}")
