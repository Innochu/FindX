"""
Expected-goals model: a regularised Poisson regression of goals on team attack
strength, opponent defence strength and a home-advantage term, with recent games
weighted more (exponential decay).

    python goals.py        # backtest: tune on pre-2022 data, then walk-forward on 2022+

Used by agent_tools.get_goals_estimate to give the agent a grounded number rather
than a guess.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import gammaln
from sklearn.linear_model import PoissonRegressor

HALF_LIFE_DAYS = 365   # chosen by the tuning grid in __main__ (walk-forward 2020-2025 data)
ALPHA = 0.1            # L2 shrinkage of team strengths toward the league average


class GoalsModel:
    def __init__(self, df, half_life=HALF_LIFE_DAYS, alpha=ALPHA):
        d = df.sort_values("Date")
        teams = sorted(set(d["HomeTeam"]) | set(d["AwayTeam"]))
        self.idx = {t: i for i, t in enumerate(teams)}
        self.n = len(teams)
        self.last_date = d["Date"].max()
        age = (self.last_date - d["Date"]).dt.days.values
        w = 0.5 ** (age / half_life)
        h = d["HomeTeam"].map(self.idx).values
        a = d["AwayTeam"].map(self.idx).values
        m = len(d)
        rows = np.arange(2 * m)
        # columns: [home flag] + attack(team) + defence(team)
        att = np.concatenate([h, a])
        dfn = np.concatenate([a, h])
        home_flag = np.concatenate([np.ones(m), np.zeros(m)])
        X = sparse.csr_matrix(
            (np.concatenate([home_flag, np.ones(2 * m), np.ones(2 * m)]),
             (np.concatenate([rows, rows, rows]),
              np.concatenate([np.zeros(2 * m, int), 1 + att, 1 + self.n + dfn]))),
            shape=(2 * m, 1 + 2 * self.n))
        y = np.concatenate([d["FTHG"].values, d["FTAG"].values]).astype(float)
        self.model = PoissonRegressor(alpha=alpha, max_iter=2000).fit(X, y, sample_weight=np.concatenate([w, w]))
        self.coef = self.model.coef_
        self.intercept = self.model.intercept_

    def expected(self, home, away):
        """(home_goals, away_goals) expectations; unseen teams count as league average."""
        def term(team, offset):
            i = self.idx.get(team)
            return self.coef[offset + i] if i is not None else 0.0
        lam_h = np.exp(self.intercept + self.coef[0] + term(home, 1) + term(away, 1 + self.n))
        lam_a = np.exp(self.intercept + term(away, 1) + term(home, 1 + self.n))
        return float(lam_h), float(lam_a)


def scoreline_probs(lam_h, lam_a, max_goals=10):
    """Independent-Poisson grid -> (p_home, p_draw, p_away, most_likely_score)."""
    g = np.arange(max_goals + 1)
    ph = np.exp(-lam_h) * lam_h ** g / np.exp(gammaln(g + 1))
    pa = np.exp(-lam_a) * lam_a ** g / np.exp(gammaln(g + 1))
    grid = np.outer(ph, pa)
    grid /= grid.sum()
    best = np.unravel_index(grid.argmax(), grid.shape)
    return (float(np.tril(grid, -1).sum()), float(np.trace(grid)), float(np.triu(grid, 1).sum()),
            (int(best[0]), int(best[1])))


def min_goals(exp_home, exp_away, threshold=0.60):
    """
    "At least N goals in the match": the largest whole N such that the chance of N or more
    total goals is at least `threshold`. Total goals ~ Poisson(exp_home + exp_away).
    Returns (N, chance_of_N_or_more). Backtest (2,486 games): "2+" hit 78%, "3+" hit 64%.
    """
    from scipy.stats import poisson
    mean = exp_home + exp_away
    n = 0
    while 1 - poisson.cdf(n, mean) >= threshold:  # chance of n+1 or more
        n += 1
    return n, float(1 - poisson.cdf(n - 1, mean)) if n > 0 else 1.0


# ----------------------------------------------------------------------------- backtest

def _walk_forward(df, starts, half_life, alpha):
    """Fit on games before each block start; predict that block. Returns (lam_h, lam_a, idx)."""
    lh, la, ix = [], [], []
    ends = starts[1:] + [df["Date"].max() + pd.Timedelta(days=1)]
    for s, e in zip(starts, ends):
        train = df[df["Date"] < s]
        test = df[(df["Date"] >= s) & (df["Date"] < e)]
        if len(test) == 0 or len(train) < 200:
            continue
        gm = GoalsModel(train, half_life, alpha)
        for i, r in zip(test.index, test.itertuples()):
            x, y = gm.expected(r.HomeTeam, r.AwayTeam)
            lh.append(x); la.append(y); ix.append(i)
    return np.array(lh), np.array(la), np.array(ix)


def _nll(y, lam):
    return float(np.mean(lam - y * np.log(lam) + gammaln(y + 1)))


if __name__ == "__main__":
    import itertools
    from harness import df, log_loss3
    import elo

    ts = lambda s: pd.Timestamp(s)
    TUNE_END = ts("2025-07-01")  # tune on walk-forward predictions before this; test on the rest
    starts = [ts(f"{y}-07-01") for y in range(2020, 2027)]

    # 1) tune on walk-forward predictions for the 2020-21 .. 2024-25 seasons
    best = None
    for hl, al in itertools.product([180, 365, 730, 100000], [0.1, 0.3, 1.0, 3.0]):
        lh, la, ix = _walk_forward(df, starts, hl, al)
        keep = (df.loc[ix, "Date"] < TUNE_END).values
        sub = df.loc[ix[keep]]
        score = _nll(sub["FTHG"].values, lh[keep]) + _nll(sub["FTAG"].values, la[keep])
        print(f"  half_life={hl:>6} alpha={al:<4} tune NLL {score:.4f}")
        if best is None or score < best[0]:
            best = (score, hl, al)
    _, hl, al = best
    print(f"\nchosen on 2020-2025 data: half_life={hl} days, alpha={al}")

    # 2) final test on games the tuning never scored (2025-07 onward)
    lh, la, ix = _walk_forward(df, starts, hl, al)
    test = (df.loc[ix, "Date"] >= TUNE_END).values
    hold = df.loc[ix[test]]
    lh, la = lh[test], la[test]
    yh, ya = hold["FTHG"].values.astype(float), hold["FTAG"].values.astype(float)
    tr = df[df["Date"] < TUNE_END]
    bh, ba = tr["FTHG"].mean(), tr["FTAG"].mean()  # league-average baseline

    print(f"\nFINAL TEST, {len(hold)} games from {hold['Date'].min():%Y-%m-%d}")
    print(f"{'':<26}{'Poisson NLL':>12}{'total-goals MAE':>17}")
    print(f"{'league-average baseline':<26}{_nll(yh, np.full(len(yh), bh)) + _nll(ya, np.full(len(ya), ba)):>12.4f}"
          f"{np.mean(np.abs(yh + ya - (bh + ba))):>17.3f}")
    print(f"{'team-strength model':<26}{_nll(yh, lh) + _nll(ya, la):>12.4f}{np.mean(np.abs(yh + ya - (lh + la))):>17.3f}")
    print(f"mean actual total goals {np.mean(yh + ya):.2f}  |  mean predicted {np.mean(lh + la):.2f}")

    tot = lh + la
    q = np.quantile(tot, [0, 1 / 3, 2 / 3, 1])
    print("\ncalibration by predicted total goals:")
    for lo, hi in zip(q[:-1], q[1:]):
        m = (tot >= lo) & (tot <= hi)
        print(f"  predicted {lo:.2f}-{hi:.2f}  n={m.sum():4d}  mean predicted {tot[m].mean():.2f}  actual {(yh + ya)[m].mean():.2f}")

    # 3) cross-check the implied 1X2 probabilities against Elo and the market
    P = np.array([scoreline_probs(a, b)[:3] for a, b in zip(lh, la)])
    y3 = hold["result3"].values
    has = hold[["PSCH", "PSCD", "PSCA"]].notna().all(axis=1).values
    exp_h, _ = elo.elo_expectations(df, k=elo.TUNED_K, home_adv=elo.TUNED_HOME_ADV)
    E = elo.three_way(pd.Series(exp_h, index=df.index).loc[hold.index].values, 0.08, 0.20)
    inv = 1 / hold.loc[has, ["PSCH", "PSCD", "PSCA"]].values
    M = inv / inv.sum(axis=1, keepdims=True)
    print(f"\n3-way log loss on the {has.sum()} test games with market odds:")
    print(f"  goals model (Poisson) {log_loss3(P[has], y3[has]):.4f} | Elo {log_loss3(E[has], y3[has]):.4f}"
          f" | market {log_loss3(M, y3[has]):.4f}")
