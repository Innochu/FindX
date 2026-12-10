import numpy as np
from harness import df, log_loss, brier, reliability


def run_elo_mov(df, k=20, home_adv=60, draw_scale=0.28):
    ratings = {}
    probs = []

    for _, row in df.iterrows():
        h, a = row["HomeTeam"], row["AwayTeam"]
        rh = ratings.get(h, 1500.0)
        ra = ratings.get(a, 1500.0)

        diff = (rh + home_adv) - ra
        exp_h = 1 / (1 + 10 ** (-diff / 400))

        p_draw = draw_scale * (1 - abs(2 * exp_h - 1))
        probs.append(np.clip(exp_h - p_draw / 2, 0.01, 0.99))

        gh, ga = row["FTHG"], row["FTAG"]
        margin = abs(gh - ga)

        if gh > ga:
            score_h = 1.0
        elif gh == ga:
            score_h = 0.5
        else:
            score_h = 0.0

        # margin-of-victory multiplier with autocorrelation damping
        if margin == 0:
            mult = 1.0
        else:
            winner_diff = diff if gh > ga else -diff
            mult = np.log(margin + 1) * (2.2 / (winner_diff * 0.001 + 2.2))

        delta = k * mult * (score_h - exp_h)
        ratings[h] = rh + delta
        ratings[a] = ra - delta

    return np.array(probs), ratings


if __name__ == "__main__":
    MIN_TRAIN = 100
    dates = df["Date"].values
    y_all = df["home_win"].values

    split = np.datetime64("2022-07-01")
    tune_mask = (dates >= dates[MIN_TRAIN]) & (dates < split)
    eval_mask = dates >= split

    best = None
    for k in [10, 15, 20, 25, 30, 40]:
        for ha in [40, 60, 80, 100]:
            for ds in [0.24, 0.28, 0.32]:
                p_all, _ = run_elo_mov(df, k=k, home_adv=ha, draw_scale=ds)
                ll = log_loss(p_all[tune_mask], y_all[tune_mask])
                if best is None or ll < best[0]:
                    best = (ll, k, ha, ds)

    ll_tune, k, ha, ds = best
    print(f"tuned 2019-22: k={k} home_adv={ha} draw_scale={ds} log_loss={ll_tune:.4f}")

    p_all, final_ratings = run_elo_mov(df, k=k, home_adv=ha, draw_scale=ds)
    p, y = p_all[eval_mask], y_all[eval_mask]

    print(f"\nHELD OUT 2022-2024  (n={len(p)})")
    print(f"log loss: {log_loss(p, y):.4f}   (plain Elo was 0.6107)")
    print(f"brier:    {brier(p, y):.4f}   (plain Elo was 0.2115)")
    print()
    print(reliability(p, y, bins=5).to_string(index=False))

    print("\ntop 6 final ratings:")
    for team, r in sorted(final_ratings.items(), key=lambda x: -x[1])[:6]:
        print(f"  {team:<16} {r:7.1f}")