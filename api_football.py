"""
Thin client for API-Football (https://www.api-football.com), v3.

Works with either access route, chosen by API_FOOTBALL_HOST in .env:
  * RapidAPI:        API_FOOTBALL_HOST=api-football-v1.p.rapidapi.com
  * Direct (api-sports): API_FOOTBALL_HOST=v3.football.api-sports.io

Response shapes below follow the public v3 docs; confirm them once against
a real response (python api_football.py fixture ...) before relying on them.
"""
import os
import sys
import datetime as dt

import requests
from dotenv import load_dotenv

load_dotenv()

PREMIER_LEAGUE_ID = 39
TIMEOUT = 20


class ApiFootballError(Exception):
    pass


def season_for(date: dt.date) -> int:
    """API-Football season = the year the season starts."""
    return date.year if date.month >= 7 else date.year - 1


def _config():
    key = os.getenv("API_FOOTBALL_KEY")
    host = os.getenv("API_FOOTBALL_HOST", "api-football-v1.p.rapidapi.com")
    if not key:
        raise ApiFootballError("API_FOOTBALL_KEY is not set (add it to .env).")
    if "rapidapi" in host:
        return f"https://{host}/v3", {"X-RapidAPI-Key": key, "X-RapidAPI-Host": host}
    return f"https://{host}", {"x-apisports-key": key}


def _get(path: str, params: dict) -> list:
    base, headers = _config()
    try:
        r = requests.get(f"{base}{path}", headers=headers, params=params, timeout=TIMEOUT)
    except requests.RequestException as e:
        raise ApiFootballError(f"network error calling API-Football: {e}") from e
    if r.status_code == 429:
        raise ApiFootballError("API-Football rate limit hit (free tier is ~100 requests/day).")
    if r.status_code != 200:
        raise ApiFootballError(f"API-Football returned HTTP {r.status_code}: {r.text[:200]}")
    body = r.json()
    errors = body.get("errors")
    if errors:  # API-Football reports quota/auth problems with HTTP 200
        raise ApiFootballError(f"API-Football error: {errors}")
    return body.get("response", [])


def list_league_teams(season: int, league: int = PREMIER_LEAGUE_ID) -> list:
    """[{'id': 50, 'name': 'Manchester City'}, ...]"""
    out = []
    for item in _get("/teams", {"league": league, "season": season}):
        out.append({"id": item["team"]["id"], "name": item["team"]["name"]})
    return out


def find_fixture(home_id: int, away_id: int, date: dt.date, league: int = PREMIER_LEAGUE_ID):
    """The fixture between these two teams on `date`, or None."""
    rows = _get("/fixtures", {"date": date.isoformat(), "league": league,
                              "season": season_for(date)})
    for row in rows:
        t = row["teams"]
        if t["home"]["id"] == home_id and t["away"]["id"] == away_id:
            return {
                "fixture_id": row["fixture"]["id"],
                "kickoff": row["fixture"]["date"],
                "venue": (row["fixture"].get("venue") or {}).get("name"),
                "status": row["fixture"]["status"]["short"],
            }
    return None


def get_match_winner_odds(fixture_id: int) -> list:
    """Per-bookmaker 1X2 decimal odds: [{'bookmaker', 'home', 'draw', 'away'}, ...]"""
    out = []
    for item in _get("/odds", {"fixture": fixture_id}):
        for bm in item.get("bookmakers", []):
            for bet in bm.get("bets", []):
                if bet.get("name") != "Match Winner":
                    continue
                vals = {v["value"]: float(v["odd"]) for v in bet.get("values", [])}
                if {"Home", "Draw", "Away"} <= vals.keys():
                    out.append({"bookmaker": bm["name"], "home": vals["Home"],
                                "draw": vals["Draw"], "away": vals["Away"]})
    return out


def get_fixture_injuries(fixture_id: int) -> list:
    """[{'team_id', 'team', 'player', 'type', 'reason'}, ...] for both sides."""
    out = []
    for item in _get("/injuries", {"fixture": fixture_id}):
        out.append({
            "team_id": item["team"]["id"],
            "team": item["team"]["name"],
            "player": item["player"]["name"],
            "type": item["player"].get("type"),
            "reason": item["player"].get("reason"),
        })
    return out


if __name__ == "__main__":
    # python api_football.py teams [season]
    # python api_football.py fixture <home_id> <away_id> <YYYY-MM-DD>
    if len(sys.argv) >= 2 and sys.argv[1] == "teams":
        season = int(sys.argv[2]) if len(sys.argv) > 2 else season_for(dt.date.today())
        for t in sorted(list_league_teams(season), key=lambda x: x["name"]):
            print(f'{t["id"]:>6}  {t["name"]}')
    elif len(sys.argv) == 5 and sys.argv[1] == "fixture":
        print(find_fixture(int(sys.argv[2]), int(sys.argv[3]),
                           dt.date.fromisoformat(sys.argv[4])))
    else:
        print(__doc__)
