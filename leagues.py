"""
The leagues the app can predict, with each data source's code for them.

A league needs two things to be listed here: past results (football-data.co.uk) and live
bookmaker odds (The Odds API). ESPN supplies badges and a fallback for final scores.
Club spellings for each league live in team_names.py.
"""

LEAGUES = {
    #        shown in the app        football-data  The Odds API                  ESPN
    "ENG": {"name": "Premier League", "fd": "E0", "odds": "soccer_epl", "espn": "eng.1"},
    "ESP": {"name": "La Liga", "fd": "SP1", "odds": "soccer_spain_la_liga", "espn": "esp.1"},
    "ITA": {"name": "Serie A", "fd": "I1", "odds": "soccer_italy_serie_a", "espn": "ita.1"},
    "GER": {"name": "Bundesliga", "fd": "D1", "odds": "soccer_germany_bundesliga", "espn": "ger.1"},
    "FRA": {"name": "Ligue 1", "fd": "F1", "odds": "soccer_france_ligue_one", "espn": "fra.1"},
}
DEFAULT = "ENG"
