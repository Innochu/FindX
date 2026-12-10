"""
Upcoming Premier League bookmaker odds from The Odds API (https://the-odds-api.com).

One request (1 credit per region per market) returns every upcoming EPL fixture
with odds, so it doubles as the fixture list. Results are cached per process.
The key is sent in the x-api-key header so it never appears in URLs or errors.

Response shape follows the public v4 docs (events -> bookmakers -> markets ->
outcomes); confirm it once against a real response: python odds_api.py
"""
import datetime as dt
import functools
import json
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

from team_names import resolve_db_name

load_dotenv()

BASE = "https://api.the-odds-api.com/v4"
SPORT = "soccer_epl"
REGIONS = os.getenv("ODDS_API_REGIONS", "uk")  # 1 credit per region requested
TIMEOUT = 20


class OddsApiError(Exception):
    pass


CACHE_FILE = Path(__file__).parent / ".cache" / "odds_events.json"
CACHE_MINUTES = float(os.getenv("ODDS_CACHE_MINUTES", "30"))


def _read_cache():
    try:
        blob = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        if time.time() - blob["fetched_at"] < CACHE_MINUTES * 60:
            return blob["events"], blob.get("remaining")
    except (OSError, ValueError, KeyError):
        pass
    return None


def _write_cache(events, remaining):
    try:
        CACHE_FILE.parent.mkdir(exist_ok=True)
        CACHE_FILE.write_text(json.dumps({"fetched_at": time.time(), "events": events,
                                          "remaining": remaining}), encoding="utf-8")
    except OSError:
        pass  # caching is best-effort


@functools.lru_cache(maxsize=1)
def upcoming_events():
    """
    All upcoming EPL events with h2h odds. Returns (events, requests_remaining).
    Shared on-disk cache (default 30 min) so repeated runs and the UI don't each
    spend a request from the monthly quota.
    """
    cached = _read_cache()
    if cached:
        return cached
    key = os.getenv("ODDS_API_KEY")
    if not key:
        raise OddsApiError("ODDS_API_KEY is not set (add it to .env).")
    try:
        r = requests.get(
            f"{BASE}/sports/{SPORT}/odds",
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
    _write_cache(events, remaining)
    return events, remaining


def find_match_odds(home_db: str, away_db: str, date: dt.date):
    """
    Odds for home_db vs away_db on `date` (UTC date, +/- 1 day for time zones).
    Returns dict, or None if no such upcoming fixture is listed.
    """
    events, remaining = upcoming_events()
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


if __name__ == "__main__":
    evs, remaining = upcoming_events()
    print(f"{len(evs)} upcoming EPL fixtures; requests remaining this month: {remaining}")
    for ev in evs[:12]:
        print(f'  {ev["commence_time"][:16]}  {ev["home_team"]} v {ev["away_team"]}'
              f'  ({len(ev.get("bookmakers", []))} bookmakers)')
