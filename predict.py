"""
Predict one upcoming fixture (Premier League, La Liga, Serie A, Bundesliga or Ligue 1) with an LLM agent.

    python predict.py --home "Man City" --away "Chelsea" --date 2026-12-12 [--verbose]

Claude calls read-only tools (Elo model, bookmaker odds, head-to-head) and
searches the web for team news, then returns a structured prediction. The
prediction is saved to predictions.db so it can be scored against the real
result later (python track.py report). This is a prediction only; nothing
here places bets.
"""
import argparse
import datetime as dt
import json
import sys

import anthropic

import agent
import goals
import track
from team_names import league_of, resolve_db_name


def _pct(x):
    return f"{100 * x:.0f}%"


def show(home, away, date, out):
    pred, results = out["prediction"], out["results"]
    print(f"\nFixture: {home} vs {away}, {date}\n")
    print("PREDICTION")
    print(f"  Home win: {_pct(pred.home_win_prob)}   Draw: {_pct(pred.draw_prob)}   "
          f"Away win: {_pct(pred.away_win_prob)}")
    _n, _c = goals.min_goals(pred.expected_home_goals, pred.expected_away_goals)
    print(f"  Likely goals: {home} {int(pred.expected_home_goals + 0.5)} - {int(pred.expected_away_goals + 0.5)} {away}")
    print(f"  Goals in the match: {_n}+  ({100 * _c:.0f}% chance of at least {_n})")
    print(f"  Confidence: {pred.confidence}\n")

    mk = results.get("get_market_odds", {})
    if "p_home" in mk:
        print("MARKET (bookmaker average, margin removed)")
        print(f"  Home win: {_pct(mk['p_home'])}   Draw: {_pct(mk['p_draw'])}   "
              f"Away win: {_pct(mk['p_away'])}   ({mk['bookmaker_count']} bookmakers)\n")
    else:
        print(f"MARKET: unavailable ({mk.get('note') or mk.get('error') or 'not queried'})\n")

    el = results.get("get_elo_prediction", {})
    if "home_elo" in el:
        print(f"ELO (data through {el['ratings_through']})")
        print(f"  {home} {el['home_elo']:.0f}   {away} {el['away_elo']:.0f}   -> "
              f"{_pct(el['p_home'])} / {_pct(el['p_draw'])} / {_pct(el['p_away'])}\n")

    print("TEAM NEWS")
    for item in pred.team_news or ["None found."]:
        print(f"  - {item}")
    if out["news_sources"]:
        print(f"  ({len(out['news_sources'])} web pages consulted)")

    print("\nKEY FACTORS")
    for f in pred.key_factors:
        print(f"  - {f}")
    print(f"\nRATIONALE\n  {pred.rationale}")
    print(f"\nCAVEATS\n  {pred.caveats}")
    for n in out["notes"]:
        print(f"  note: {n}")
    print("\n" + "-" * 60)
    print("This is a prediction only. No bet has been placed and none will be.")
    print("Any wagering decision is yours alone.")


def to_json(home, away, date, out, saved_id):
    return {
        "id": saved_id, "home": home, "away": away, "date": date, "model": out["model"],
        "prediction": out["prediction"].model_dump(), "results": out["results"],
        "news_sources": out["news_sources"], "notes": out["notes"],
    }


def main():
    for stream in (sys.stdout, sys.stderr):  # Windows console: allow en dashes etc.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--home", required=True)
    ap.add_argument("--away", required=True)
    ap.add_argument("--date", required=True, help="YYYY-MM-DD")
    ap.add_argument("--verbose", action="store_true", help="print each tool call and web source")
    ap.add_argument("--no-news", action="store_true", help="skip the web search for team news")
    ap.add_argument("--no-save", action="store_true", help="do not record this prediction")
    ap.add_argument("--json", action="store_true", help="print machine-readable JSON only")
    args = ap.parse_args()

    def fail(msg):
        if args.json:
            print(json.dumps({"error": msg}))
            sys.exit(1)
        sys.exit(msg)

    try:
        dt.date.fromisoformat(args.date)
    except ValueError:
        fail("--date must be YYYY-MM-DD")
    home, away = resolve_db_name(args.home), resolve_db_name(args.away)
    for label, db, raw in (("home", home, args.home), ("away", away, args.away)):
        if not db:
            fail(f"Unrecognised {label} team '{raw}'. Supported: Premier League, La Liga, Serie A, Bundesliga, Ligue 1.")

    if league_of(home) != league_of(away):
        fail(f"{args.home} and {args.away} play in different leagues.")

    auth_help = ("No Claude credentials found. Either run `ant auth login`, "
                 "or set ANTHROPIC_API_KEY in .env.")

    def on_event(kind, data):
        if not args.verbose or args.json:
            return
        if kind == "tool":
            print(f"[tool] {data['name']}({json.dumps(data['input'])})\n       -> {data['output'][:500]}\n")
        elif kind == "news":
            print(f"[news] {data['title']}  {data['url']}")

    try:
        out = agent.run_prediction(home, away, args.date, news=not args.no_news, on_event=on_event)
    except anthropic.AuthenticationError:
        fail(f"Claude rejected the credentials. {auth_help}")
    except anthropic.APIStatusError as e:
        fail(f"Anthropic API error ({e.status_code}): {e.message}")
    except anthropic.APIConnectionError:
        fail("Could not reach the Anthropic API. Check your connection.")
    except (TypeError, anthropic.AnthropicError) as e:
        if "authentication" in str(e).lower():  # SDK raises TypeError when no credentials exist
            fail(auth_help)
        raise

    try:  # betting-site odds for the payout table; best effort, never blocks a prediction
        import odds_api
        out["bet_odds"] = odds_api.bet_markets(home, away, dt.date.fromisoformat(args.date))
    except Exception as e:  # noqa: BLE001
        out["bet_odds"] = None
        out.setdefault("notes", []).append(f"Betting odds for the payout table could not be loaded: {e}")

    saved_id = None
    if not args.no_save:
        saved_id = track.save_prediction(home, away, args.date, out, news_enabled=not args.no_news)

    if args.json:
        print(json.dumps(to_json(home, away, args.date, out, saved_id)))
    else:
        show(home, away, args.date, out)
        if saved_id:
            print(f"(saved as prediction #{saved_id}; score it later with: python track.py update)")


if __name__ == "__main__":
    main()
