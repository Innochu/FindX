"""
Rebuild football.db from the results files in data/ (one per league and season,
named <league>_<season>.csv, from football-data.co.uk).

    python explore.py             # rebuild from the files already there
    python explore.py --download  # first fetch any missing season files
"""
import sys
import urllib.request
from pathlib import Path

import duckdb

from leagues import LEAGUES

ROOT = Path(__file__).parent
SEASONS = ["1920", "2021", "2122", "2223", "2324", "2425", "2526", "2627"]


def download_missing() -> list:
    fetched = []
    for league in LEAGUES.values():
        for season in SEASONS:
            dest = ROOT / "data" / f"{league['fd']}_{season}.csv"
            if dest.exists():
                continue
            url = f"https://www.football-data.co.uk/mmz4281/{season}/{league['fd']}.csv"
            with urllib.request.urlopen(url, timeout=30) as r:
                body = r.read()
            if b"HomeTeam" not in body[:2000]:
                raise RuntimeError(f"{url} does not look like a results file")
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(body)
            fetched.append(dest.name)
    return fetched


def build() -> None:
    con = duckdb.connect(str(ROOT / "football.db"))
    con.execute(f"""
        CREATE OR REPLACE TABLE matches AS
        SELECT * FROM read_csv_auto('{(ROOT / "data").as_posix()}/*_*.csv', union_by_name=true)
        WHERE HomeTeam IS NOT NULL AND FTR IS NOT NULL
    """)
    print(con.execute("""
        SELECT Div, count(*) AS matches, min(Date) AS first, max(Date) AS last FROM matches GROUP BY Div ORDER BY Div
    """).df().to_string(index=False))
    con.close()


if __name__ == "__main__":
    if "--download" in sys.argv:
        print("downloaded:", ", ".join(download_missing()) or "nothing was missing")
    build()
