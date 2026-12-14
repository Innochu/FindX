"""
What a stake would return on common football bets, from a betting site's decimal odds.

This is arithmetic for information only (return = stake x odds). The app never places
a bet; any wagering decision is the user's alone.

    python payouts.py     # self-test on made-up odds
"""
import numpy as np
from scipy.stats import poisson

STAKES = (500, 1000, 3000, 5000)  # naira
PREFERRED_SITE = "Betway"         # listed by the odds feed and used in Nigeria


def pick_side(p_home: float, p_away: float) -> str:
    """The team the agent rates likelier to win (draws are not a 'pick')."""
    return "home" if p_home >= p_away else "away"


def usable_bookmakers(snapshot: dict, side: str) -> list:
    """Bookmakers that list every market needed for this side's bets."""
    need = {side, f"dc_{side}_draw", "over_1_5"}
    return [b for b, o in snapshot.get("bookmakers", {}).items() if need <= o.keys()]


def default_bookmaker(names: list) -> int:
    return names.index(PREFERRED_SITE) if PREFERRED_SITE in names else 0


def _conditional_over(exp_home, exp_away, side, include_draw, n=12):
    """P(total goals >= 2 | win)  or  P(total >= 2 | win or draw), from independent Poissons."""
    g = np.arange(n + 1)
    grid = np.outer(poisson.pmf(g, exp_home), poisson.pmf(g, exp_away))
    i, j = np.meshgrid(g, g, indexing="ij")
    mine, theirs = (i, j) if side == "home" else (j, i)
    cond = (mine >= theirs) if include_draw else (mine > theirs)
    total = grid[cond].sum()
    return float(grid[cond & (i + j >= 2)].sum() / total) if total > 0 else None


def build_bets(snapshot, bookmaker, side, team, p_home, p_draw, p_away, exp_home=None, exp_away=None):
    """
    Rows [{bet, odds, chance, estimate}]. `chance` is the agent's probability (None if
    unknown). The two combined bets multiply the two prices, which is only an estimate:
    a bookmaker's own price for the combination is usually lower because the outcomes
    are linked.
    """
    o = snapshot["bookmakers"][bookmaker]
    p_win = p_home if side == "home" else p_away
    p_wd = p_win + p_draw
    have_goals = exp_home is not None and exp_away is not None
    p_over = float(1 - poisson.cdf(1, exp_home + exp_away)) if have_goals else None
    c_win = _conditional_over(exp_home, exp_away, side, False) if have_goals else None
    c_wd = _conditional_over(exp_home, exp_away, side, True) if have_goals else None
    win, wd, over = o[side], o[f"dc_{side}_draw"], o["over_1_5"]
    return [
        {"bet": f"{team} to win", "odds": win, "chance": p_win, "estimate": False},
        {"bet": f"{team} to win or draw", "odds": wd, "chance": p_wd, "estimate": False},
        {"bet": "Over 1.5 goals (2 or more)", "odds": over, "chance": p_over, "estimate": False},
        {"bet": f"{team} to win + over 1.5 goals", "odds": round(win * over, 2),
         "chance": p_win * c_win if c_win is not None else None, "estimate": True},
        {"bet": f"{team} to win or draw + over 1.5 goals", "odds": round(wd * over, 2),
         "chance": p_wd * c_wd if c_wd is not None else None, "estimate": True},
    ]


def money(x: int) -> str:
    return f"₦{x:,}"


def payout(stake: int, odds: float) -> int:
    """Total returned if the bet wins (stake included), rounded to the nearest naira."""
    return int(round(stake * odds, 6) + 0.5)  # round() first: 3562.4999999 must count as 3562.5


def table_rows(bets):
    """Display rows: one per bet, a column per stake showing total return and profit."""
    out = []
    for b in bets:
        row = {"Bet": b["bet"] + (" (est.)" if b["estimate"] else ""), "Odds": f"{b['odds']:.2f}",
               "Agent's chance": "–" if b["chance"] is None else f"{100 * b['chance']:.0f}%"}
        for s in STAKES:
            r = payout(s, b["odds"])
            row[f"Stake {money(s)}"] = f"{money(r)} (+{money(r - s)})"
        out.append(row)
    return out


if __name__ == "__main__":
    snap = {"bookmakers": {"Betway": {"home": 1.85, "draw": 3.4, "away": 3.9, "dc_home_draw": 1.22,
                                      "dc_away_draw": 1.85, "dc_home_away": 1.3, "over_1_5": 1.17}}}
    assert usable_bookmakers(snap, "home") == ["Betway"] and default_bookmaker(["Betway"]) == 0
    assert pick_side(0.5, 0.2) == "home" and pick_side(0.2, 0.5) == "away"
    assert payout(1000, 1.85) == 1850 and payout(500, 1.17) == 585 and payout(3000, 1.225) == 3675
    bets = build_bets(snap, "Betway", "home", "Aston Villa", 0.50, 0.25, 0.25, 1.4, 1.2)
    assert [round(b["odds"], 2) for b in bets] == [1.85, 1.22, 1.17, 2.16, 1.43]
    for b in bets:
        assert 0 < b["chance"] < 1
    # the combined chance can never exceed either leg's chance
    assert bets[3]["chance"] <= bets[0]["chance"] and bets[4]["chance"] <= bets[1]["chance"]
    assert bets[3]["chance"] <= bets[2]["chance"] + 1e-9 and bets[4]["chance"] <= bets[2]["chance"] + 1e-9
    for r in table_rows(bets):
        print(r)
    print("payout self-test OK")
