import numpy as np
from harness import all_df, df, log_loss, brier, matches, reliability
from team_names import league_of


def elo_prob(rh, ra, home_adv=60, draw_scale=0.28, draw_floor=0.0):
    """
    Two ratings -> (p_home, p_draw, p_away, exp_h).
    exp_h is the raw (unclipped) Elo expectation; run_elo's rating update
    needs it, while p_home is the clipped display/scoring probability.
    draw_floor=0 reproduces the original draw model exactly.
    """
    exp_h = 1 / (1 + 10 ** ((ra - (rh + home_adv)) / 400))
    p_draw = draw_floor + draw_scale * (1 - abs(2 * exp_h - 1))
    p_home = np.clip(exp_h - p_draw / 2, 0.01, 0.99)
    p_away = max(0.0, 1 - p_home - p_draw)
    return p_home, p_draw, p_away, exp_h


def run_elo(df, k=20, home_adv=60, draw_scale=0.28):
    """
    Returns array of home-win probabilities, one per game,
    each computed from ratings that existed BEFORE that game.
    """
    ratings = {}
    probs = []

    for _, row in df.iterrows():
        h, a = row["HomeTeam"], row["AwayTeam"]
        rh = ratings.get(h, 1500.0)
        ra = ratings.get(a, 1500.0)

        p_home, _, _, exp_h = elo_prob(rh, ra, home_adv, draw_scale)
        probs.append(p_home)

        if row["FTR"] == "H":
            score_h = 1.0
        elif row["FTR"] == "D":
            score_h = 0.5
        else:
            score_h = 0.0

        delta = k * (score_h - exp_h)
        ratings[h] = rh + delta
        ratings[a] = ra - delta

    return np.array(probs), ratings


def elo_expectations(df, k=25, home_adv=40):
    """
    Per-game pre-match Elo expectation exp_h (same replay as run_elo), plus
    final ratings. Rating updates never depend on the draw model, so draw
    parameters can be tuned afterwards on this array without replaying.
    """
    ratings = {}
    exps = []
    for h, a, ftr in zip(df["HomeTeam"], df["AwayTeam"], df["FTR"]):
        rh = ratings.get(h, 1500.0)
        ra = ratings.get(a, 1500.0)
        exp_h = 1 / (1 + 10 ** ((ra - (rh + home_adv)) / 400))
        exps.append(exp_h)
        score_h = 1.0 if ftr == "H" else 0.5 if ftr == "D" else 0.0
        delta = k * (score_h - exp_h)
        ratings[h] = rh + delta
        ratings[a] = ra - delta
    return np.array(exps), ratings


def three_way(exp_h, draw_floor=0.0, draw_scale=0.28):
    """Vectorised (n, 3) [home, draw, away] probabilities from expectations."""
    exp_h = np.asarray(exp_h)
    p_draw = draw_floor + draw_scale * (1 - np.abs(2 * exp_h - 1))
    P = np.column_stack([exp_h - p_draw / 2, p_draw, (1 - exp_h) - p_draw / 2])
    P = np.clip(P, 0.005, None)
    return P / P.sum(axis=1, keepdims=True)


# k and home_adv come from this file's grid search on 2019-2022 data. The draw
# model (floor + scale) was retuned separately by compare.py on 3-way log loss
# over the same window; run_elo's own default draw_scale (0.28) is unchanged so
# the original benchmark stays reproducible.
TUNED_K = 25
TUNED_HOME_ADV = 40
TUNED_DRAW_SCALE = 0.20
TUNED_DRAW_FLOOR = 0.08


def latest_ratings(k=TUNED_K, home_adv=TUNED_HOME_ADV, draw_scale=0.28):
    """Final ratings dict after replaying every game in the database. Clubs only ever meet others in
    their own league here, so one pass over all leagues gives the same numbers as one pass each."""
    _, ratings = run_elo(all_df, k=k, home_adv=home_adv, draw_scale=draw_scale)
    return ratings


def predict_fixture(home_team, away_team, ratings=None,
                    home_adv=TUNED_HOME_ADV, draw_scale=TUNED_DRAW_SCALE,
                    draw_floor=TUNED_DRAW_FLOOR):
    """
    Win/draw/loss probabilities for one fixture, using team names exactly as
    they appear in football.db. Teams never seen get the default 1500 rating
    and are flagged so callers can warn instead of presenting a confident number.
    """
    if ratings is None:
        ratings = latest_ratings()
    rh = ratings.get(home_team, 1500.0)
    ra = ratings.get(away_team, 1500.0)
    p_home, p_draw, p_away, _ = elo_prob(rh, ra, home_adv, draw_scale, draw_floor)
    return {
        "home_elo": round(float(rh), 1),
        "away_elo": round(float(ra), 1),
        "p_home": round(float(p_home), 4),
        "p_draw": round(float(p_draw), 4),
        "p_away": round(float(p_away), 4),
        "home_is_default_rating": home_team not in ratings,
        "away_is_default_rating": away_team not in ratings,
        "ratings_through": str(matches(league_of(home_team) or "ENG")["Date"].max())[:10],
    }


if __name__ == "__main__":
    MIN_TRAIN = 100
    dates = df["Date"].values
    y_all = df["home_win"].values

    split = np.datetime64("2022-07-01")
    tune_mask = (dates >= dates[MIN_TRAIN]) & (dates < split)
    eval_mask = dates >= split

    print(f"tune games: {tune_mask.sum()}   eval games: {eval_mask.sum()}\n")

    best = None
    for k in [10, 15, 20, 25, 30, 40]:
        for ha in [40, 60, 80, 100]:
            p_all, _ = run_elo(df, k=k, home_adv=ha)
            ll = log_loss(p_all[tune_mask], y_all[tune_mask])
            if best is None or ll < best[0]:
                best = (ll, k, ha)

    ll_tune, k, ha = best
    print(f"tuned on 2019-2022: k={k} home_adv={ha} log_loss={ll_tune:.4f}")

    p_all, final_ratings = run_elo(df, k=k, home_adv=ha)
    p, y = p_all[eval_mask], y_all[eval_mask]

    print(f"\nHELD OUT 2022-2024  (n={len(p)})")
    print(f"log loss: {log_loss(p, y):.4f}")
    print(f"brier:    {brier(p, y):.4f}")
    print()
    print(reliability(p, y, bins=5).to_string(index=False))

    print("\ntop 6 final ratings:")
    for team, r in sorted(final_ratings.items(), key=lambda x: -x[1])[:6]:
        print(f"  {team:<16} {r:7.1f}")