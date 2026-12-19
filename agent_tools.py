"""
Read-only tools the LLM agent can call. Every tool returns a JSON string and
catches its own errors, so a failure becomes information the model can reason
about ("odds unavailable") instead of a crash. Nothing here can place a bet.
"""
import datetime as dt
import functools
import json

from anthropic import beta_tool

import api_football
import elo
import goals
import odds_api
from harness import matches
from team_names import league_of, resolve_api_id, resolve_db_name


@functools.lru_cache(maxsize=None)
def _goals_model(league):
    return goals.GoalsModel(matches(league))  # scoring rates differ by league, so one model each


@functools.lru_cache(maxsize=1)
def _ratings():
    return elo.latest_ratings()


def _unknown_team(name: str) -> str:
    return json.dumps({"error": f"Team '{name}' is not recognised (supported: Premier League, La Liga, Serie A, Bundesliga, Ligue 1)."})


@beta_tool
def get_elo_prediction(home_team: str, away_team: str) -> str:
    """Get this project's Elo-based win/draw/loss probabilities for a fixture.

    Ratings are built from historical Premier League results in football.db and
    reflect form up to the 'ratings_through' date returned.

    Args:
        home_team: Home team name, e.g. "Man City".
        away_team: Away team name, e.g. "Arsenal".
    """
    h, a = resolve_db_name(home_team), resolve_db_name(away_team)
    if not h:
        return _unknown_team(home_team)
    if not a:
        return _unknown_team(away_team)
    try:
        out = elo.predict_fixture(h, a, ratings=_ratings())
    except Exception as e:  # noqa: BLE001 - surface to the model, don't crash
        return json.dumps({"error": f"Elo prediction failed: {e}"})
    warnings = []
    if out["home_is_default_rating"] or out["away_is_default_rating"]:
        warnings.append("A team has no history in the database; default rating 1500 used. "
                        "Treat this prediction as low-confidence.")
    days_old = (dt.date.today() - dt.date.fromisoformat(out["ratings_through"])).days
    if days_old > 30:
        warnings.append(f"Ratings are {days_old} days old (data through "
                        f"{out['ratings_through']}); recent form is not reflected.")
    if warnings:
        out["warnings"] = warnings
    return json.dumps(out)


def _devig(odds_rows):
    """Mean of per-bookmaker proportionally de-vigged probabilities."""
    ps = []
    for o in odds_rows:
        inv = [1 / o["home"], 1 / o["draw"], 1 / o["away"]]
        total = sum(inv)
        ps.append([x / total for x in inv])
    n = len(ps)
    return [round(sum(p[i] for p in ps) / n, 4) for i in range(3)], n


@beta_tool
def get_market_odds(home_team: str, away_team: str, fixture_date: str) -> str:
    """Get current bookmaker-implied win/draw/loss probabilities for a fixture.

    Odds are averaged across bookmakers with the bookmaker margin removed. This
    is usually the strongest single signal; large disagreement with the Elo
    model deserves an explanation.

    Args:
        home_team: Home team name.
        away_team: Away team name.
        fixture_date: Fixture date as YYYY-MM-DD.
    """
    h, a = resolve_db_name(home_team), resolve_db_name(away_team)
    if not h:
        return _unknown_team(home_team)
    if not a:
        return _unknown_team(away_team)
    try:
        date = dt.date.fromisoformat(fixture_date)
        match = odds_api.find_match_odds(h, a, date)
    except (odds_api.OddsApiError, ValueError) as e:
        return json.dumps({"error": str(e)})
    if match is None:
        return json.dumps({"note": f"No upcoming {home_team} (home) vs {away_team} (away) fixture "
                                   f"listed near {fixture_date}. It may not exist, may already be "
                                   "played, or may be too far ahead for bookmakers to have posted."})
    if not match["odds"]:
        return json.dumps({"kickoff": match["kickoff"], "note": "Fixture listed but no odds posted yet."})
    (ph, pd_, pa), n = _devig(match["odds"])
    return json.dumps({"kickoff": match["kickoff"], "bookmaker_count": n,
                       "p_home": ph, "p_draw": pd_, "p_away": pa})


@beta_tool
def get_team_news(home_team: str, away_team: str, fixture_date: str) -> str:
    """Get injuries and suspensions reported for both teams for a fixture.

    Args:
        home_team: Home team name.
        away_team: Away team name.
        fixture_date: Fixture date as YYYY-MM-DD.
    """
    h_id, a_id = resolve_api_id(home_team), resolve_api_id(away_team)
    if not resolve_db_name(home_team):
        return _unknown_team(home_team)
    if not resolve_db_name(away_team):
        return _unknown_team(away_team)
    if h_id is None or a_id is None:
        return json.dumps({"note": "Injury/team-news data is not available (no injury data source "
                                   "is configured). Do not assume the squads are fully fit."})
    try:
        fx = api_football.find_fixture(h_id, a_id, dt.date.fromisoformat(fixture_date))
        if not fx:
            return json.dumps({"note": f"No fixture found on {fixture_date}; cannot look up injuries."})
        rows = api_football.get_fixture_injuries(fx["fixture_id"])
    except (api_football.ApiFootballError, ValueError) as e:
        return json.dumps({"note": f"Injury data unavailable: {e}. Do not assume the squads are fully fit."})
    out = {home_team: [], away_team: []}
    for r in rows:
        side = home_team if r["team_id"] == h_id else away_team
        if len(out[side]) < 10:
            out[side].append({"player": r["player"], "type": r["type"], "reason": r["reason"]})
    return json.dumps({"injuries": out, "note": "Empty list means none reported, not that data is complete."})


@beta_tool
def get_head_to_head(home_team: str, away_team: str, n: int = 5) -> str:
    """Get the most recent past meetings between two teams (either venue).

    Args:
        home_team: First team name.
        away_team: Second team name.
        n: How many meetings to return (default 5).
    """
    h, a = resolve_db_name(home_team), resolve_db_name(away_team)
    if not h:
        return _unknown_team(home_team)
    if not a:
        return _unknown_team(away_team)
    df = matches(league_of(h))
    m = df[((df["HomeTeam"] == h) & (df["AwayTeam"] == a)) |
           ((df["HomeTeam"] == a) & (df["AwayTeam"] == h))].sort_values("Date").tail(max(1, min(n, 10)))
    meetings = [{"date": str(r["Date"])[:10], "home": r["HomeTeam"], "away": r["AwayTeam"],
                 "score": f'{int(r["FTHG"])}-{int(r["FTAG"])}'} for _, r in m.iterrows()]
    return json.dumps({"meetings": meetings})


@beta_tool
def get_goals_estimate(home_team: str, away_team: str) -> str:
    """Get a statistical estimate of how many goals each team is expected to score.

    Built from each team's recent attacking and defensive record (Poisson model).
    It separates the two teams (who is likelier to score more) better than it
    predicts the overall total, which is hard to forecast. Use it as the starting
    point for your expected-goals figures and adjust modestly for team news.

    Args:
        home_team: Home team name.
        away_team: Away team name.
    """
    h, a = resolve_db_name(home_team), resolve_db_name(away_team)
    if not h:
        return _unknown_team(home_team)
    if not a:
        return _unknown_team(away_team)
    try:
        gm = _goals_model(league_of(h))
        lam_h, lam_a = gm.expected(h, a)
        ph, pd_, pa, (sh, sa) = goals.scoreline_probs(lam_h, lam_a)
    except Exception as e:  # noqa: BLE001
        return json.dumps({"error": f"Goals estimate failed: {e}"})
    out = {"expected_home_goals": round(lam_h, 2), "expected_away_goals": round(lam_a, 2),
           "expected_total_goals": round(lam_h + lam_a, 2), "most_likely_score": f"{sh}-{sa}",
           "implied_p_home": round(ph, 3), "implied_p_draw": round(pd_, 3), "implied_p_away": round(pa, 3),
           "data_through": str(gm.last_date)[:10]}
    unseen = [t for t in (h, a) if t not in gm.idx]
    if unseen:
        out["warning"] = f"No history for {', '.join(unseen)}; league-average strength assumed."
    return json.dumps(out)


ALL_TOOLS = [get_elo_prediction, get_market_odds, get_team_news, get_head_to_head, get_goals_estimate]
