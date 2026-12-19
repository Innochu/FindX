"""
Upcoming Premier League bookmaker odds from The Odds API (https://the-odds-api.com).

One request (1 credit per region per market) returns every upcoming EPL fixture
with odds, so it doubles as the fixture list. Results are cached per process.
The key is sent in the x-api-key header so it never appears in URLs or errors.

Response shape follows the public v4 docs (events -> bookmakers -> markets ->
outcomes); confirm it once against a real response: python odds_api.py
"""
import datetime as dt
import json
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

from leagues import DEFAULT, LEAGUES
from team_names import league_of, resolve_db_name

load_dotenv()

BASE = "https://api.the-odds-api.com/v4"
REGIONS = os.getenv("ODDS_API_REGIONS", "uk")  # 1 credit per region requested
TIMEOUT = 20


class OddsApiError(Exception):
    pass


CACHE_DIR = Path(__file__).parent / ".cache"
CACHE_MINUTES = float(os.getenv("ODDS_CACHE_MINUTES", "30"))


def _cache_file(league):
    return CACHE_DIR / f"odds_events_{league}.json"


def _read_cache(league):
    try:
        blob = json.loads(_cache_file(league).read_text(encoding="utf-8"))
        if time.time() - blob["fetched_at"] < CACHE_MINUTES * 60:
            return blob["events"], blob.get("remaining")
    except (OSError, ValueError, KeyError):
        pass
    return None


def _write_cache(league, events, remaining):
    try:
        path = _cache_file(league)
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")  # write then swap, so a parallel reader never sees half a file
        tmp.write_text(json.dumps({"fetched_at": time.time(), "events": events,
                                   "remaining": remaining}), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass  # caching is best-effort


def upcoming_events(league: str = DEFAULT):
    """
    All upcoming events in one league (a code from leagues.py) with h2h odds. Returns (events, requests_remaining).
    Shared on-disk cache (default 30 min) so repeated runs and the UI don't each
    spend a request from the monthly quota.
    """
    cached = _read_cache(league)
    if cached:
        return cached
    key = os.getenv("ODDS_API_KEY")
    if not key:
        raise OddsApiError("ODDS_API_KEY is not set (add it to .env).")
    try:
        r = requests.get(
            f"{BASE}/sports/{LEAGUES[league]['odds']}/odds",
            headers={"x-api-key": key},
            params={"regions": REGIONS, "markets": "h2h", "oddsFormat": "decimal"},
            timeout=TIMEOUT,
        )
    except requests.RequestException as e:
        raise OddsApiError(f"network error calling The Odds API: {e}") from e
    if r.status_code == 401:
        raise OddsApiError("The Odds API rejected the key (HTTP 401).")
    if r.status_code == 429:
        raise OddsApiError("The Odds API rate limit or monthly quota reached.")
    if r.status_code != 200:
        raise OddsApiError(f"The Odds API returned HTTP {r.status_code}: {r.text[:200]}")
    events, remaining = r.json(), r.headers.get("x-requests-remaining")
    _write_cache(league, events, remaining)
    return events, remaining


def find_match_odds(home_db: str, away_db: str, date: dt.date):
    """
    Odds for home_db vs away_db on `date` (UTC date, +/- 1 day for time zones).
    Returns dict, or None if no such upcoming fixture is listed.
    """
    events, remaining = upcoming_events(league_of(home_db) or DEFAULT)
    for ev in events:
        if resolve_db_name(ev["home_team"]) != home_db or resolve_db_name(ev["away_team"]) != away_db:
            continue
        kickoff = dt.datetime.fromisoformat(ev["commence_time"].replace("Z", "+00:00"))
        if abs((kickoff.date() - date).days) > 1:
            continue
        rows = []
        for bm in ev.get("bookmakers", []):
            for mk in bm.get("markets", []):
                if mk.get("key") != "h2h":
                    continue
                price = {o["name"]: float(o["price"]) for o in mk.get("outcomes", [])}
                h, a, d = price.get(ev["home_team"]), price.get(ev["away_team"]), price.get("Draw")
                if h and a and d:
                    rows.append({"bookmaker": bm["title"], "home": h, "draw": d, "away": a})
        return {"kickoff": ev["commence_time"], "odds": rows, "requests_remaining": remaining}
    return None


BET_MARKETS = "h2h,double_chance,alternate_totals"  # 3 credits per fetch (1 per market per region)


def bet_markets(home_db: str, away_db: str, date: dt.date):
    """
    Per-bookmaker odds for the bets the UI prices: win/draw/win, double chance and
    over/under 1.5 goals. Costs 3 credits. Returns None if the fixture isn't listed.
    {"bookmakers": {title: {"home","draw","away","dc_home_draw","dc_away_draw",
                            "dc_home_away","over_1_5","under_1_5"}}, ...}
    """
    league = league_of(home_db) or DEFAULT
    events, _ = upcoming_events(league)  # fixture list (cached) just to find the event id
    ev = None
    for e in events:
        if resolve_db_name(e["home_team"]) == home_db and resolve_db_name(e["away_team"]) == away_db:
            ko = dt.datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00"))
            if abs((ko.date() - date).days) <= 1:
                ev = e
                break
    if ev is None:
        return None
    key = os.getenv("ODDS_API_KEY")
    if not key:
        raise OddsApiError("ODDS_API_KEY is not set (add it to .env).")
    try:
        r = requests.get(f"{BASE}/sports/{LEAGUES[league]['odds']}/events/{ev['id']}/odds", headers={"x-api-key": key},
                         params={"regions": REGIONS, "markets": BET_MARKETS, "oddsFormat": "decimal"},
                         timeout=TIMEOUT)
    except requests.RequestException as e:
        raise OddsApiError(f"network error calling The Odds API: {e}") from e
    if r.status_code == 429:
        raise OddsApiError("The Odds API rate limit or monthly quota reached.")
    if r.status_code != 200:
        raise OddsApiError(f"The Odds API returned HTTP {r.status_code}: {r.text[:200]}")
    data = r.json()
    h, a = ev["home_team"], ev["away_team"]
    books = {}
    for bm in data.get("bookmakers", []):
        row = {}
        for mk in bm.get("markets", []):
            for o in mk.get("outcomes", []):
                name, price = o.get("name"), o.get("price")
                if price is None:
                    continue
                if mk["key"] == "h2h":
                    k = "home" if name == h else "away" if name == a else "draw" if name == "Draw" else None
                elif mk["key"] == "double_chance":
                    k = {f"{h} or Draw": "dc_home_draw", f"{a} or Draw": "dc_away_draw",
                         f"{h} or {a}": "dc_home_away"}.get(name)
                elif mk["key"] == "alternate_totals" and o.get("point") == 1.5:
                    k = "over_1_5" if name == "Over" else "under_1_5" if name == "Under" else None
                else:
                    k = None
                if k:
                    row[k] = float(price)
        if row:
            books[bm["title"]] = row
    return {"fetched_at": dt.datetime.now().isoformat(timespec="seconds"), "kickoff": ev["commence_time"],
            "home_team": h, "away_team": a, "credits_used": r.headers.get("x-requests-last"),
            "requests_remaining": r.headers.get("x-requests-remaining"), "bookmakers": books}


if __name__ == "__main__":
    evs, remaining = upcoming_events()
    print(f"{len(evs)} upcoming Premier League fixtures; requests remaining this month: {remaining}")
    for ev in evs[:12]:
        print(f'  {ev["commence_time"][:16]}  {ev["home_team"]} v {ev["away_team"]}'
              f'  ({len(ev.get("bookmakers", []))} bookmakers)')
