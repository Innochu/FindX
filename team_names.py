"""
Static team-name mapping between football-data.co.uk naming (used in
football.db) and API-Football naming/ids. No fuzzy matching: an unknown
name resolves to None so callers can warn explicitly.

api_football_id is None until you fill it in. Run
    python api_football.py teams
(needs API_FOOTBALL_KEY in .env) to print the ids, then paste them below.
"""
import re

# (db_name, api_football_name, extra_aliases, api_football_id)
_TEAMS = [
    ("Arsenal", "Arsenal", [], None),
    ("Aston Villa", "Aston Villa", ["villa"], None),
    ("Bournemouth", "Bournemouth", ["afc bournemouth"], None),
    ("Brentford", "Brentford", [], None),
    ("Brighton", "Brighton", ["brighton and hove albion", "brighton & hove albion"], None),
    ("Burnley", "Burnley", [], None),
    ("Chelsea", "Chelsea", [], None),
    ("Coventry", "Coventry", ["coventry city"], None),
    ("Crystal Palace", "Crystal Palace", ["palace"], None),
    ("Everton", "Everton", [], None),
    ("Fulham", "Fulham", [], None),
    ("Hull", "Hull City", ["hull"], None),
    ("Ipswich", "Ipswich", ["ipswich town"], None),
    ("Leeds", "Leeds", ["leeds united"], None),
    ("Leicester", "Leicester", ["leicester city"], None),
    ("Liverpool", "Liverpool", [], None),
    ("Luton", "Luton", ["luton town"], None),
    ("Man City", "Manchester City", ["man city", "city", "mcfc"], None),
    ("Man United", "Manchester United", ["man utd", "man united", "united", "mufc"], None),
    ("Newcastle", "Newcastle", ["newcastle united", "newcastle utd"], None),
    ("Norwich", "Norwich", ["norwich city"], None),
    ("Nott'm Forest", "Nottingham Forest", ["nottm forest", "notts forest", "forest"], None),
    ("Sheffield United", "Sheffield Utd", ["sheffield utd", "sheff utd"], None),
    ("Southampton", "Southampton", [], None),
    ("Sunderland", "Sunderland", [], None),
    ("Tottenham", "Tottenham", ["spurs", "tottenham hotspur"], None),
    ("Watford", "Watford", [], None),
    ("West Brom", "West Brom", ["west bromwich albion", "west bromwich"], None),
    ("West Ham", "West Ham", ["west ham united"], None),
    ("Wolves", "Wolves", ["wolverhampton", "wolverhampton wanderers"], None),
]


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


_INDEX = {}
for _db, _api, _aliases, _id in _TEAMS:
    for _name in [_db, _api, *_aliases]:
        _INDEX[_norm(_name)] = _db

_BY_DB = {db: (api, tid) for db, api, _a, tid in _TEAMS}


def resolve_db_name(user_input: str):
    """Name as stored in football.db, or None if unrecognised."""
    return _INDEX.get(_norm(user_input or ""))


def resolve_api_name(user_input: str):
    db = resolve_db_name(user_input)
    return _BY_DB[db][0] if db else None


def resolve_api_id(user_input: str):
    """API-Football team id, or None if unrecognised or not filled in yet."""
    db = resolve_db_name(user_input)
    return _BY_DB[db][1] if db else None


def all_teams():
    """[(db_name, api_football_name, api_football_id), ...]"""
    return [(db, api, tid) for db, api, _a, tid in _TEAMS]
