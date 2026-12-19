"""
The bet slip: the bets a user has ticked across matches, and what they would return as
one accumulator. Information only: the app never places a bet.

A slip entry is just {prediction_id: {"site": <bookmaker>, "idx": <row in the bet table>}}.
Odds are NOT stored on it. They are always recomputed from the odds saved with each
prediction, so a refreshed price can never leave the slip showing a stale number.
One pick per match, as bookmakers require for accumulators.

    python slip.py     # self-test
"""
import json
import math
from pathlib import Path

import pandas as pd

import payouts
from team_names import display

SLIP_FILE = Path(__file__).parent / ".cache" / "slip.json"
BET_ROWS = 5  # rows in payouts.build_bets


def load() -> dict:
    try:
        data = json.loads(SLIP_FILE.read_text(encoding="utf-8"))
        return {str(k): v for k, v in data.items() if isinstance(v, dict) and "idx" in v and "site" in v}
    except (OSError, ValueError):
        return {}


def save(slip: dict) -> None:
    try:
        SLIP_FILE.parent.mkdir(exist_ok=True)
        SLIP_FILE.write_text(json.dumps(slip), encoding="utf-8")
    except OSError:
        pass  # persistence is best-effort


def leg_won(idx: int, side: str, outcome: str, home_goals: int, away_goals: int) -> bool:
    """Did bet-table row `idx` win, given the final result (outcome is H, D or A)?"""
    mine = "H" if side == "home" else "A"
    win = outcome == mine
    win_or_draw = outcome in (mine, "D")
    over = home_goals + away_goals >= 2
    return [win, win_or_draw, over, win and over, win_or_draw and over][idx]


def resolve(slip: dict, runs: pd.DataFrame) -> list:
    """
    Turn slip entries into legs using the saved predictions in `runs` (track.latest_runs()).
    Each leg: match, date, bet, site, odds, chance, estimate, result ('Won'/'Lost'/'Pending'),
    or {"missing": reason} when the odds can no longer be found.
    """
    legs = []
    for pid, entry in slip.items():
        rows = runs[runs["id"] == int(pid)]
        if rows.empty:
            continue
        r = rows.iloc[0]
        leg = {"pid": pid, "match": f"{display(r['home'])} v {display(r['away'])}", "date": r["fixture_date"],
               "site": entry["site"], "idx": entry["idx"]}
        snap = json.loads(r["bet_odds"]) if isinstance(r["bet_odds"], str) else None
        side = payouts.pick_side(r["p_home"], r["p_away"])
        if not snap or entry["site"] not in payouts.usable_bookmakers(snap, side):
            leg["missing"] = "These odds are no longer available for this site."
            legs.append(leg)
            continue
        eh, ea = (None, None) if pd.isna(r["exp_home_goals"]) else (r["exp_home_goals"], r["exp_away_goals"])
        team = display(r["home"] if side == "home" else r["away"])
        b = payouts.build_bets(snap, entry["site"], side, team, r["p_home"], r["p_draw"], r["p_away"], eh, ea)[entry["idx"]]
        leg.update(bet=b["bet"] + (" (est.)" if b["estimate"] else ""), odds=b["odds"], chance=b["chance"],
                   estimate=b["estimate"])
        if pd.isna(r["outcome"]):
            leg["result"] = "Pending"
        else:
            won = leg_won(entry["idx"], side, r["outcome"], int(r["home_goals"]), int(r["away_goals"]))
            leg["result"] = "Won" if won else "Lost"
        legs.append(leg)
    legs.sort(key=lambda l: (l["date"], l["match"]))
    return legs


def totals(legs: list) -> dict:
    """Accumulator maths over the legs that still have odds."""
    ok = [l for l in legs if "missing" not in l]
    if not ok:
        return {"n": 0}
    odds = math.prod(l["odds"] for l in ok)
    chances = [l["chance"] for l in ok]
    chance = None if any(c is None for c in chances) else math.prod(chances)
    results = {l["result"] for l in ok}
    status = "Lost" if "Lost" in results else "Won" if results == {"Won"} else "Pending"
    return {"n": len(ok), "odds": odds, "chance": chance, "status": status,
            "has_estimate": any(l["estimate"] for l in ok),
            "sites": sorted({l["site"] for l in ok})}


def stake_rows(total_odds: float) -> list:
    rows = []
    for s in payouts.STAKES:
        r = payouts.payout(s, total_odds)
        rows.append({"Stake": payouts.money(s), "Total return if every bet wins": payouts.money(r),
                     "Profit": f"+{payouts.money(r - s)}"})
    return rows


if __name__ == "__main__":
    # --- leg_won across every outcome, for a home pick and an away pick
    assert [leg_won(i, "home", "H", 2, 1) for i in range(5)] == [True, True, True, True, True]
    assert [leg_won(i, "home", "D", 1, 1) for i in range(5)] == [False, True, True, False, True]
    assert [leg_won(i, "home", "A", 0, 1) for i in range(5)] == [False, False, False, False, False]
    assert [leg_won(i, "away", "A", 0, 2) for i in range(5)] == [True, True, True, True, True]
    assert [leg_won(i, "away", "D", 0, 0) for i in range(5)] == [False, True, False, False, False]
    assert [leg_won(i, "home", "H", 1, 0) for i in range(5)] == [True, True, False, False, False]

    # --- resolve + totals on made-up predictions
    odds = lambda w, wd, o: {"fetched_at": "x", "bookmakers": {"Betway": {
        "home": w, "draw": 3.4, "away": 4.0, "dc_home_draw": wd, "dc_away_draw": 1.9, "over_1_5": o}}}
    runs = pd.DataFrame([
        {"id": 1, "home": "Arsenal", "away": "Fulham", "fixture_date": "2026-12-20", "p_home": .6, "p_draw": .2,
         "p_away": .2, "exp_home_goals": 1.8, "exp_away_goals": 1.0, "outcome": None, "home_goals": None,
         "away_goals": None, "bet_odds": json.dumps(odds(1.5, 1.2, 1.2))},
        {"id": 2, "home": "Chelsea", "away": "Leeds", "fixture_date": "2026-12-21", "p_home": .5, "p_draw": .25,
         "p_away": .25, "exp_home_goals": 1.5, "exp_away_goals": 1.1, "outcome": None, "home_goals": None,
         "away_goals": None, "bet_odds": json.dumps(odds(2.0, 1.3, 1.25))},
        {"id": 3, "home": "Everton", "away": "Brentford", "fixture_date": "2026-12-12", "p_home": .3, "p_draw": .3,
         "p_away": .4, "exp_home_goals": 1.1, "exp_away_goals": 1.4, "outcome": "A", "home_goals": 0,
         "away_goals": 2, "bet_odds": json.dumps(odds(3.0, 1.6, 1.3))},
        {"id": 4, "home": "Spurs", "away": "Hull", "fixture_date": "2026-12-22", "p_home": .6, "p_draw": .2,
         "p_away": .2, "exp_home_goals": None, "exp_away_goals": None, "outcome": None, "home_goals": None,
         "away_goals": None, "bet_odds": None},
    ])
    runs = runs.astype({"exp_home_goals": float, "exp_away_goals": float})
    slip = {"1": {"site": "Betway", "idx": 0},   # Arsenal win          @1.50
            "2": {"site": "Betway", "idx": 2},   # over 1.5             @1.25
            "3": {"site": "Betway", "idx": 1},   # Brentford win/draw   @1.90 (played: won)
            "4": {"site": "Betway", "idx": 0},   # no odds saved
            "9": {"site": "Betway", "idx": 0}}   # unknown prediction -> ignored
    legs = resolve(slip, runs)
    assert [l["pid"] for l in legs] == ["3", "1", "2", "4"]
    ok = [l for l in legs if "missing" not in l]
    assert [round(l["odds"], 2) for l in ok] == [1.9, 1.5, 1.25] and legs[-1].get("missing")
    t = totals(legs)
    assert t["n"] == 3 and abs(t["odds"] - 1.9 * 1.5 * 1.25) < 1e-9 and t["status"] == "Pending"
    assert [l["result"] for l in ok] == ["Won", "Pending", "Pending"]
    rows = stake_rows(t["odds"])
    assert rows[1]["Total return if every bet wins"] == payouts.money(payouts.payout(1000, 3.5625))
    # a lost leg makes the whole slip lost; all-won makes it won
    runs.loc[runs.id == 1, ["outcome", "home_goals", "away_goals"]] = ["A", 0, 1]
    assert totals(resolve({"1": slip["1"], "3": slip["3"]}, runs))["status"] == "Lost"
    assert totals(resolve({"3": slip["3"]}, runs))["status"] == "Won"
    assert totals([])["n"] == 0
    # saving and loading
    import tempfile
    SLIP_FILE = Path(tempfile.mkdtemp()) / "slip.json"
    save({"1": {"site": "Betway", "idx": 2}})
    assert load() == {"1": {"site": "Betway", "idx": 2}}
    print("slip self-test OK")
