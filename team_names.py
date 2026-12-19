"""
Static team-name mapping between football-data.co.uk naming (used in
football.db) and API-Football naming/ids. No fuzzy matching: an unknown
name resolves to None so callers can warn explicitly.

api_football_id is None until you fill it in. Run
    python api_football.py teams
(needs API_FOOTBALL_KEY in .env) to print the ids, then paste them below.
"""
import re
import unicodedata

# Premier League clubs: (db_name, api_football_name, extra_aliases, api_football_id)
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

# Other leagues: db_name (football-data.co.uk) -> (name shown in the app, spellings used by other sources)
_OTHER = {
    "ESP": {
        "Alaves": ("Alavés", []), "Ath Bilbao": ("Athletic Bilbao", ["Athletic Club"]),
        "Ath Madrid": ("Atlético Madrid", []), "Barcelona": ("Barcelona", []), "Betis": ("Real Betis", []),
        "Celta": ("Celta Vigo", []), "Elche": ("Elche", ["Elche CF"]), "Espanol": ("Espanyol", []),
        "Getafe": ("Getafe", []), "La Coruna": ("Deportivo La Coruña", ["Deportivo"]), "Levante": ("Levante", []),
        "Malaga": ("Málaga", []), "Osasuna": ("Osasuna", ["CA Osasuna"]), "Real Madrid": ("Real Madrid", []),
        "Santander": ("Racing Santander", ["Real Racing Club de Santander"]), "Sevilla": ("Sevilla", []),
        "Sociedad": ("Real Sociedad", []), "Valencia": ("Valencia", []),
        "Vallecano": ("Rayo Vallecano", []), "Villarreal": ("Villarreal", []),
    },
    "ITA": {
        "Atalanta": ("Atalanta", ["Atalanta BC"]), "Bologna": ("Bologna", []), "Cagliari": ("Cagliari", []),
        "Como": ("Como", []), "Fiorentina": ("Fiorentina", []), "Frosinone": ("Frosinone", []),
        "Genoa": ("Genoa", []), "Inter": ("Inter Milan", ["Internazionale"]), "Juventus": ("Juventus", []),
        "Lazio": ("Lazio", []), "Lecce": ("Lecce", []), "Milan": ("AC Milan", []), "Monza": ("Monza", []),
        "Napoli": ("Napoli", []), "Parma": ("Parma", []), "Roma": ("Roma", ["AS Roma"]),
        "Sassuolo": ("Sassuolo", []), "Torino": ("Torino", []), "Udinese": ("Udinese", []),
        "Venezia": ("Venezia", []),
    },
    "GER": {
        "Augsburg": ("Augsburg", ["FC Augsburg"]), "Bayern Munich": ("Bayern Munich", []),
        "Dortmund": ("Borussia Dortmund", []), "Ein Frankfurt": ("Eintracht Frankfurt", []),
        "Elversberg": ("Elversberg", ["SV Elversberg"]), "FC Koln": ("Cologne", ["1. FC Köln", "FC Cologne"]),
        "Freiburg": ("Freiburg", ["SC Freiburg"]), "Hamburg": ("Hamburg", ["Hamburger SV", "Hamburg SV"]),
        "Hoffenheim": ("Hoffenheim", ["TSG Hoffenheim"]), "Leverkusen": ("Bayer Leverkusen", []),
        "M'gladbach": ("Borussia Mönchengladbach", []), "Mainz": ("Mainz", ["FSV Mainz 05"]),
        "Paderborn": ("Paderborn", ["SC Paderborn", "SC Paderborn 07"]), "RB Leipzig": ("RB Leipzig", []),
        "Schalke 04": ("Schalke 04", ["FC Schalke 04"]), "Stuttgart": ("Stuttgart", ["VfB Stuttgart"]),
        "Union Berlin": ("Union Berlin", ["1. FC Union Berlin"]), "Werder Bremen": ("Werder Bremen", []),
    },
    "FRA": {
        "Angers": ("Angers", []), "Auxerre": ("Auxerre", ["AJ Auxerre"]), "Brest": ("Brest", []),
        "Le Havre": ("Le Havre", ["Le Havre AC"]), "Le Mans": ("Le Mans", ["Le Mans FC"]),
        "Lens": ("Lens", ["RC Lens"]), "Lille": ("Lille", []), "Lorient": ("Lorient", []), "Lyon": ("Lyon", []),
        "Marseille": ("Marseille", []), "Monaco": ("Monaco", ["AS Monaco"]), "Nice": ("Nice", []),
        "Paris FC": ("Paris FC", []), "Paris SG": ("Paris Saint-Germain", ["Paris Saint Germain", "PSG"]),
        "Rennes": ("Rennes", ["Stade Rennais"]), "Strasbourg": ("Strasbourg", []),
        "Toulouse": ("Toulouse", []), "Troyes": ("Troyes", []),
    },
}


def _norm(s: str) -> str:
    """Lower case, no accents or punctuation: 'Atlético Madrid' -> 'atleticomadrid'."""
    plain = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", plain.lower())


_INDEX = {}
for _db, _api, _aliases, _id in _TEAMS:
    for _name in [_db, _api, *_aliases]:
        _INDEX[_norm(_name)] = _db

_BY_DB = {db: (api, tid) for db, api, _a, tid in _TEAMS}
_LEAGUE = {db: "ENG" for db, *_ in _TEAMS}
_DISPLAY = {}
for _code, _clubs in _OTHER.items():
    for _db, (_shown, _aliases) in _clubs.items():
        for _name in [_db, _shown, *_aliases]:
            _INDEX[_norm(_name)] = _db
        _BY_DB[_db] = (_shown, None)
        _LEAGUE[_db] = _code
        _DISPLAY[_db] = _shown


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


def league_of(db_name: str):
    """League code (see leagues.py) for a club, or None if unknown."""
    return _LEAGUE.get(db_name)


def display(db_name: str) -> str:
    """The name to show people, e.g. 'Ath Madrid' -> 'Atlético Madrid'. Premier League names are unchanged."""
    return _DISPLAY.get(db_name, db_name)


def all_teams(league: str = None):
    """[(db_name, api_football_name, api_football_id), ...], optionally for one league."""
    return [(db, api, tid) for db, (api, tid) in _BY_DB.items() if league is None or _LEAGUE[db] == league]
