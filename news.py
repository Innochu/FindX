"""
Latest news for one club, in any of the leagues below, from free public feeds: a Google News
search for the club, plus ESPN's and BBC Sport's club feeds where they exist (those two add
pictures and summaries). No Claude calls and no API credits.

Only stories whose HEADLINE names the club are kept, so the list is about that club and not
football in general.

Everything returned here is text written by other sites: the UI escapes it before showing
it, and it is never passed to the prediction agent.

    python news.py "Real Madrid"
"""
import datetime as dt
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from pathlib import Path
from xml.etree import ElementTree as ET

# shown in this order; the code is ESPN's name for the competition
LEAGUES = {
    "Premier League (England)": "eng.1",
    "La Liga (Spain)": "esp.1",
    "Serie A (Italy)": "ita.1",
    "Bundesliga (Germany)": "ger.1",
    "Ligue 1 (France)": "fra.1",
    "Eredivisie (Netherlands)": "ned.1",
    "Primeira Liga (Portugal)": "por.1",
    "Süper Lig (Turkey)": "tur.1",
    "Premiership (Scotland)": "sco.1",
    "Saudi Pro League": "ksa.1",
    "MLS (USA and Canada)": "usa.1",
    "Professional League (Nigeria)": "nga.1",
}

SITE = "https://site.api.espn.com/apis/site/v2/sports/soccer/{code}/{what}"
GOOGLE_URL = "https://news.google.com/rss/search?"
BBC_URL = "https://feeds.bbci.co.uk/sport/football/teams/{slug}/rss.xml"
THUMBNAIL = "{http://search.yahoo.com/mrss/}thumbnail"
CACHE_DIR = Path(__file__).parent / ".cache"
CLUBS_TTL_SECONDS = 7 * 24 * 3600

# What headlines call each club, where that differs from the official name. The first entry is also
# what gets searched for, unless _SEARCH_AS says otherwise.
_ALIASES = {
    # England
    "AFC Bournemouth": ["Bournemouth"], "Brighton & Hove Albion": ["Brighton"], "Coventry City": ["Coventry"],
    "Hull City": ["Hull City", "Hull"], "Ipswich Town": ["Ipswich"], "Leeds United": ["Leeds"],
    "Manchester City": ["Man City", "Manchester City"],
    "Manchester United": ["Manchester United", "Man United", "Man Utd"],
    "Newcastle United": ["Newcastle"], "Nottingham Forest": ["Nottingham Forest", "Nott'm Forest", "Forest"],
    "Tottenham Hotspur": ["Tottenham", "Spurs"], "Wolverhampton Wanderers": ["Wolves"],
    "West Ham United": ["West Ham"], "Aston Villa": ["Aston Villa", "Villa"],
    "Crystal Palace": ["Crystal Palace", "Palace"],
    # Spain
    "Athletic Club": ["Athletic Bilbao", "Athletic Club"], "Atlético Madrid": ["Atletico Madrid", "Atleti"],
    "Barcelona": ["Barcelona", "Barca"], "Celta Vigo": ["Celta"], "Rayo Vallecano": ["Rayo"],
    "Real Betis": ["Real Betis", "Betis"], "Racing Santander": ["Racing Santander"],
    "Deportivo": ["Deportivo La Coruna", "Deportivo de La Coruna", "Depor"],
    # Italy
    "AC Milan": ["AC Milan", "Milan"], "Internazionale": ["Inter Milan", "Internazionale", "Inter"],
    "AS Roma": ["Roma"], "Juventus": ["Juventus", "Juve"],
    # Germany
    "Bayern Munich": ["Bayern"], "Borussia Dortmund": ["Dortmund", "BVB"],
    "Borussia Mönchengladbach": ["Gladbach", "Monchengladbach"], "Bayer Leverkusen": ["Leverkusen"],
    "Eintracht Frankfurt": ["Frankfurt"], "FC Cologne": ["Cologne", "Koln"], "1. FC Union Berlin": ["Union Berlin"],
    "TSG Hoffenheim": ["Hoffenheim"], "VfB Stuttgart": ["Stuttgart"], "Werder Bremen": ["Werder Bremen", "Bremen"],
    "Hamburg SV": ["Hamburg", "HSV"], "SC Paderborn 07": ["Paderborn"], "Schalke 04": ["Schalke"],
    "SV Elversberg": ["Elversberg"],
    # France
    "Paris Saint-Germain": ["PSG", "Paris Saint-Germain", "Paris St-Germain", "Paris St Germain"],
    "AS Monaco": ["Monaco"], "Stade Rennais": ["Rennes", "Stade Rennais"], "AJ Auxerre": ["Auxerre"],
    "Le Havre AC": ["Le Havre"], "Lyon": ["Lyon", "Lyonnais"],
    # Netherlands, Portugal, Scotland
    "Ajax Amsterdam": ["Ajax"], "PSV Eindhoven": ["PSV"], "Feyenoord Rotterdam": ["Feyenoord"],
    "NEC Nijmegen": ["NEC"], "AZ Alkmaar": ["AZ Alkmaar", "AZ"], "FC Twente": ["Twente"], "FC Utrecht": ["Utrecht"],
    "FC Groningen": ["Groningen"], "Sporting CP": ["Sporting CP", "Sporting Lisbon", "Sporting"],
    "FC Porto": ["Porto"], "Vitória de Guimaraes": ["Vitoria Guimaraes", "Guimaraes"],
    "C.D. Nacional": ["CD Nacional", "Nacional da Madeira"], "FC Famalicao": ["Famalicao"],
    "Heart of Midlothian": ["Hearts", "Heart of Midlothian"], "Dundee United": ["Dundee United", "Dundee Utd"],
    # Turkey, MLS, Nigeria, Saudi Arabia
    "Istanbul Basaksehir": ["Basaksehir"], "Amed SFK": ["Amedspor", "Amed"], "Erzurum BB": ["Erzurumspor", "Erzurum"],
    "Gaziantep FK": ["Gaziantep"], "Çorum FK": ["Corum"],
    "Red Bull New York": ["Red Bulls", "Red Bull New York"], "D.C. United": ["DC United", "D.C. United"],
    "New York City FC": ["NYCFC", "New York City FC"],
    "Rangers International": ["Enugu Rangers", "Rangers International"],
    "Shooting Stars SC": ["Shooting Stars", "3SC"], "Kun Khalifat FC": ["Khalifat"],
    "Al Nassr": ["Al-Nassr", "Al Nassr"], "Al Hilal": ["Al-Hilal", "Al Hilal"],
    "Al Ittihad": ["Al-Ittihad", "Al Ittihad"], "Al Ahli": ["Al-Ahli", "Al Ahli"],
}
_SEARCH_AS = {"Como": "Como 1907", "Nice": "OGC Nice", "Lens": "RC Lens", "Rangers": "Rangers FC",
              "Telstar": "SC Telstar", "Excelsior": "Excelsior Rotterdam"}
# a name that also belongs to a different club: these phrases are blanked out before matching
_NOT_THIS_CLUB = {
    "AC Milan": ["Inter Milan"], "Internazionale": ["Inter Miami"], "Dundee": ["Dundee United", "Dundee Utd"],
    "Rangers": ["Queens Park Rangers", "Texas Rangers", "New York Rangers", "Enugu Rangers"],
    "Nottingham Forest": ["Forest Green"], "Sporting CP": ["Sporting Kansas", "Sporting Gijon"],
    "FC Porto": ["Porto Alegre"], "Aston Villa": ["David Villa"],
}
# pages that are listings or betting tips rather than news
_NOT_NEWS = re.compile(r"live football updates|related matches|line-?ups?:|head-to-head|scores? & highlights|"
                       r"live streams?|how to watch|tv channel|prediction|betting|\bodds\b|\btickets?\b|fantasy|"
                       r"live scores?|fixtures today|web oficial del|official (web)?site$|sito ufficiale$", re.I)


def _get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "football-predict"}),
                                timeout=15) as r:
        return r.read()


def _fold(text: str) -> str:
    """Drop accents so 'Atlético' and 'Atletico' match."""
    return "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))


def parse_clubs(body: bytes) -> list:
    out = []
    for entry in json.loads(body)["sports"][0]["leagues"][0]["teams"]:
        t = entry["team"]
        logos = t.get("logos") or []
        out.append({"name": t["displayName"], "id": t["id"], "logo": logos[0]["href"] if logos else None,
                    "color": "#" + (t.get("color") or "2d6a4f"),
                    "abbr": t.get("abbreviation") or t["displayName"][:3].upper()})
    return sorted(out, key=lambda c: _fold(c["name"]).lower())


def clubs(code: str) -> list:
    """This season's clubs in a league, cached for a week. Empty if they cannot be fetched."""
    cache = CACHE_DIR / f"clubs_{code}.json"
    if cache.exists() and time.time() - cache.stat().st_mtime < CLUBS_TTL_SECONDS:
        try:
            return json.loads(cache.read_text(encoding="utf-8"))
        except ValueError:
            pass
    try:
        out = parse_clubs(_get(SITE.format(code=code, what="teams")))
        cache.parent.mkdir(exist_ok=True)
        cache.write_text(json.dumps(out), encoding="utf-8")
        return out
    except Exception:  # noqa: BLE001 - fall back to the old list if there is one
        try:
            return json.loads(cache.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []


def aliases(name: str) -> list:
    """The names a headline might use for this club."""
    if name in _ALIASES:
        return _ALIASES[name]
    short = re.sub(r"^(FC|SC|AC|AS|AJ|SV|RC|CF)\s+|\s+(FC|SC|CF|SFK)$", "", name).strip()
    return [short] if short == name else [short, name]


def names_club(headline: str, name: str) -> bool:
    """Does the headline name this club? Whole words only, capitals respected."""
    text = _fold(headline)
    for other in _NOT_THIS_CLUB.get(name, []):
        text = text.replace(_fold(other), " ")
    return any(re.search(rf"(?<!\w){re.escape(_fold(a))}(?!\w)", text) for a in aliases(name))


def parse_google(body: bytes) -> list:
    out = []
    for item in ET.fromstring(body).findall(".//item"):
        outlet = (item.findtext("source") or "Google News").strip()
        title = (item.findtext("title") or "").strip().removesuffix(f" - {outlet}")
        when = item.findtext("pubDate")
        out.append({"title": title, "summary": "", "link": item.findtext("link") or "",
                    "published": parsedate_to_datetime(when) if when else None, "image": None, "source": outlet})
    return out


def parse_bbc(body: bytes) -> list:
    out = []
    for item in ET.fromstring(body).findall(".//item"):
        thumb = item.find(THUMBNAIL)
        when = item.findtext("pubDate")
        out.append({"title": (item.findtext("title") or "").strip(),
                    "summary": (item.findtext("description") or "").strip(),
                    "link": (item.findtext("link") or "").split("?")[0],  # drop the tracking parameters
                    "published": parsedate_to_datetime(when) if when else None,
                    "image": thumb.get("url") if thumb is not None else None,
                    "source": "BBC Sport"})
    return out


def parse_espn(body: bytes) -> list:
    out = []
    for a in json.loads(body).get("articles", []):
        when = a.get("published")
        images = a.get("images") or []
        out.append({"title": (a.get("headline") or "").strip(),
                    "summary": (a.get("description") or "").strip(),
                    "link": ((a.get("links") or {}).get("web") or {}).get("href", ""),
                    "published": dt.datetime.fromisoformat(when.replace("Z", "+00:00")) if when else None,
                    "image": images[0].get("url") if images else None,
                    "source": "ESPN"})
    return out


def select(articles: list, name: str, limit: int = 30) -> list:
    """Stories about this club, newest first: no repeats, listings, betting tips or unsafe links."""
    oldest = dt.datetime.min.replace(tzinfo=dt.timezone.utc)
    soon = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=1)
    seen, out = set(), []
    # pictured stories go first among repeats of the same headline
    for a in sorted(articles, key=lambda x: (x["published"] or oldest, bool(x["image"])), reverse=True):
        key = "".join(ch for ch in _fold(a["title"]).lower() if ch.isalnum())
        if not key or key in seen or not a["link"].startswith(("https://", "http://")):
            continue
        if not names_club(a["title"], name) or _NOT_NEWS.search(a["title"]):
            continue
        if a["published"] and a["published"] > soon:  # listing pages dated in the future
            continue
        seen.add(key)
        out.append(a)
    return out[:limit]


def fetch(code: str, club: dict) -> tuple:
    """(articles, problems) for one club from clubs(code). One source failing still returns the others."""
    name = club["name"]
    query = urllib.parse.urlencode({"q": f'"{_SEARCH_AS.get(name, aliases(name)[0])}" football when:14d',
                                    "hl": "en-GB", "gl": "GB", "ceid": "GB:en"})
    slug = re.sub(r"[^a-z0-9]+", "-", _fold(name).lower()).strip("-")
    sources = [("Google News", GOOGLE_URL + query, parse_google),
               ("ESPN", SITE.format(code=code, what=f"news?team={club['id']}&limit=25"), parse_espn),
               ("BBC Sport", BBC_URL.format(slug=slug), parse_bbc)]

    def one(source):
        label, url, parse = source
        try:
            return parse(_get(url)), None
        except urllib.error.HTTPError as e:
            if e.code == 404 and label == "BBC Sport":  # the BBC has no feed for many clubs
                return [], None
            return [], f"{label}: {e}"
        except Exception as e:  # noqa: BLE001
            return [], f"{label}: {e}"

    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(one, sources))
    return select([a for items, _ in results for a in items], name), [p for _, p in results if p]


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    wanted = _fold(" ".join(sys.argv[1:]) or "Arsenal").lower()
    for code in LEAGUES.values():
        club = next((c for c in clubs(code)
                     if any(wanted in _fold(n).lower() for n in [c["name"], *aliases(c["name"])])), None)
        if club:
            break
    else:
        sys.exit("Unknown club.")
    items, errs = fetch(code, club)
    print(f"{club['name']}: {len(items)} stories")
    for a in items[:10]:
        print(f"{a['published']:%d %b %H:%M}  {a['source'][:18]:<18}  {a['title']}")
    for e in errs:
        print("problem:", e)
