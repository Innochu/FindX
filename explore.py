import duckdb

con = duckdb.connect("football.db")
con.execute("""
    CREATE OR REPLACE TABLE matches AS
    SELECT * FROM read_csv_auto('data/E0_*.csv', union_by_name=true)
""")

print(con.execute("SELECT count(*) FROM matches").fetchall())
print(con.execute("""
    SELECT min(Date) AS first, max(Date) AS last, count(*) AS n
    FROM matches
""").df().to_string())