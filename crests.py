"""
Club crests and colours for the UI, from ESPN's public teams feeds (the same unofficial
source the results fallback uses). Fetched once and cached for a week in
.cache/crests.json. The browser loads the crest images from ESPN's CDN; if the feed or
an image is unavailable the UI falls back to a coloured initials badge.
"""
import functools
import html
import json
import time
import urllib.request
from pathlib import Path

from leagues import LEAGUES
from team_names import resolve_db_name

URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/{code}/teams"
CACHE = Path(__file__).parent / ".cache" / "crests_all.json"
TTL_SECONDS = 7 * 24 * 3600


@functools.lru_cache(maxsize=1)
def _load() -> dict:
    if CACHE.exists() and time.time() - CACHE.stat().st_mtime < TTL_SECONDS:
        try:
            return json.loads(CACHE.read_text(encoding="utf-8"))
        except ValueError:
            pass
    try:
        teams = []
        for league in LEAGUES.values():
            with urllib.request.urlopen(URL.format(code=league["espn"]), timeout=15) as r:
                teams += json.loads(r.read())["sports"][0]["leagues"][0]["teams"]
        out = {}
        for t in teams:
            t = t["team"]
            name = resolve_db_name(t["displayName"])
            if not name:
                continue
            logos = t.get("logos") or []
            out[name] = {"logo": logos[0]["href"] if logos else None,
                         "color": "#" + (t.get("color") or "2d6a4f"),
                         "abbr": t.get("abbreviation") or name[:3].upper()}
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_text(json.dumps(out), encoding="utf-8")
        return out
    except Exception:  # noqa: BLE001 - cosmetic data; never break the app
        if CACHE.exists():
            try:
                return json.loads(CACHE.read_text(encoding="utf-8"))
            except ValueError:
                pass
        return {}


def info(team: str) -> dict:
    d = _load().get(team) or {}
    return {"logo": d.get("logo"), "color": d.get("color", "#2d6a4f"),
            "abbr": d.get("abbr") or team[:3].upper()}


def badge_html(team: str, size: int = 28) -> str:
    """Round crest 'medallion' (light disc so dark crests stay visible on a dark page)."""
    i = info(team)
    name = html.escape(team)
    if i["logo"]:
        inner = f'<img src="{html.escape(i["logo"])}" alt="{name}" loading="lazy">'
        return f'<span class="crest" style="width:{size}px;height:{size}px" title="{name}">{inner}</span>'
    initials = html.escape(i["abbr"][:3])
    return (f'<span class="crest init" style="width:{size}px;height:{size}px;background:{i["color"]};'
            f'font-size:{max(size // 3, 9)}px" title="{name}">{initials}</span>')
