"""
Predict one upcoming Premier League fixture with an LLM agent.

    python predict.py --home "Man City" --away "Arsenal" --date 2026-12-20 [--verbose]

Phase 1: Claude calls read-only tools (Elo model, bookmaker odds, injuries,
head-to-head) and writes up its research.
Phase 2: a second call turns that research into a validated structured
prediction. The output is a prediction only; nothing here places bets.
"""
import argparse
import datetime as dt
import json
import os
import sys
from typing import Literal

import anthropic
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5")

SYSTEM_PROMPT = """You are a football (soccer) match analyst. You are given one \
upcoming Premier League fixture and tools that return data about it.

Process: call the tools you need (at minimum the Elo prediction and market odds \
when available), then finish with a short plain-text research summary covering \
what each source says, where they agree or disagree, and what is missing.

Rules:
- Bookmaker odds are usually the best single estimate; deviate from them only \
with a stated reason, and keep deviations modest.
- If a tool returns a warning or error (stale ratings, unknown team, no odds yet, \
no injury data), say so and lower your confidence accordingly. Never present a \
number as confident when its inputs were missing or stale.
- You only produce a prediction. Never recommend placing a bet, suggest stakes, \
or imply you can or will act on anything. Do not give betting advice."""


class Prediction(BaseModel):
    home_win_prob: float
    draw_prob: float
    away_win_prob: float
    confidence: Literal["low", "medium", "high"]
    key_factors: list[str]
    rationale: str
    caveats: str


def _text_of(content) -> str:
    return "".join(b.text for b in content if getattr(b, "type", "") == "text")


def _result_text(block) -> str:
    c = block.get("content") if isinstance(block, dict) else getattr(block, "content", "")
    if isinstance(c, list):
        return "".join(x.get("text", "") if isinstance(x, dict) else getattr(x, "text", "") for x in c)
    return str(c)


def gather(client, home, away, date, verbose):
    """Phase 1: run the tool loop. Returns (research_log, tool_results_by_name)."""
    from agent_tools import ALL_TOOLS

    runner = client.beta.messages.tool_runner(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        tools=ALL_TOOLS,
        messages=[{"role": "user", "content":
                   f"Research this fixture: {home} (home) vs {away} (away) on {date}."}],
    )
    log, results = [], {}
    final_text = ""
    for message in runner:
        names = {b.id: (b.name, b.input) for b in message.content if b.type == "tool_use"}
        final_text = _text_of(message.content) or final_text
        if not names:
            continue
        reply = runner.generate_tool_call_response()  # cached; tools still run once
        if reply is None:
            continue
        for block in reply["content"]:
            tid = block.get("tool_use_id") if isinstance(block, dict) else block.tool_use_id
            name, inp = names.get(tid, ("?", {}))
            text = _result_text(block)
            try:
                results[name] = json.loads(text)
            except json.JSONDecodeError:
                results[name] = {"raw": text}
            log.append(f"TOOL {name}({json.dumps(inp)}) ->\n{text}")
            if verbose:
                print(f"[tool] {name}({json.dumps(inp)})\n       -> {text[:600]}\n")
    log.append(f"ANALYST SUMMARY:\n{final_text}")
    return "\n\n".join(log), results


def finalize(client, home, away, date, research):
    """Phase 2: structured prediction from the research log (no tools offered)."""
    resp = client.messages.parse(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content":
                   f"Fixture: {home} (home) vs {away} (away) on {date}.\n\n"
                   f"Research gathered:\n{research}\n\n"
                   "Give the final prediction. The three probabilities must sum to 1. "
                   "Write the rationale and caveats as a standalone explanation for a "
                   "reader who has not seen the research log: do not refer to drafts, "
                   "earlier summaries, corrections or 'the log'."}],
        output_format=Prediction,
    )
    if resp.stop_reason == "refusal":
        raise RuntimeError(f"Model declined to answer: {resp.stop_details}")
    return resp.parsed_output


def _pct(x):
    return f"{100 * x:.0f}%"


def show(home, away, date, pred, results):
    total = pred.home_win_prob + pred.draw_prob + pred.away_win_prob
    h, d, a = (p / total for p in (pred.home_win_prob, pred.draw_prob, pred.away_win_prob))
    print(f"\nFixture: {home} vs {away}, {date}\n")
    print("PREDICTION")
    print(f"  Home win: {_pct(h)}   Draw: {_pct(d)}   Away win: {_pct(a)}")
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

    print("KEY FACTORS")
    for f in pred.key_factors:
        print(f"  - {f}")
    print(f"\nRATIONALE\n  {pred.rationale}")
    print(f"\nCAVEATS\n  {pred.caveats}")
    print("\n" + "-" * 60)
    print("This is a prediction only. No bet has been placed and none will be.")
    print("Any wagering decision is yours alone.")


def main():
    # Model text contains characters (en dashes etc.) that the Windows console's
    # legacy code page can't print.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--home", required=True)
    ap.add_argument("--away", required=True)
    ap.add_argument("--date", required=True, help="YYYY-MM-DD")
    ap.add_argument("--verbose", action="store_true", help="print each tool call and result")
    args = ap.parse_args()

    try:
        dt.date.fromisoformat(args.date)
    except ValueError:
        sys.exit("--date must be YYYY-MM-DD")
    from team_names import resolve_db_name
    for label, name in (("home", args.home), ("away", args.away)):
        if not resolve_db_name(name):
            sys.exit(f"Unrecognised {label} team '{name}'. "
                     "Only English Premier League clubs are supported in v1.")

    # Credentials resolve automatically: ANTHROPIC_API_KEY (from .env or the
    # environment) first, otherwise a login from `ant auth login`.
    auth_help = ("No Claude credentials found. Either run `ant auth login`, "
                 "or set ANTHROPIC_API_KEY in .env.")
    try:
        client = anthropic.Anthropic()
    except anthropic.AnthropicError:
        sys.exit(auth_help)
    try:
        research, results = gather(client, args.home, args.away, args.date, args.verbose)
        pred = finalize(client, args.home, args.away, args.date, research)
    except anthropic.AuthenticationError:
        sys.exit(f"Claude rejected the credentials. {auth_help}")
    except TypeError as e:
        # With no credentials at all, the SDK raises TypeError at request time.
        if "authentication" in str(e).lower():
            sys.exit(auth_help)
        raise
    except anthropic.APIStatusError as e:
        sys.exit(f"Anthropic API error ({e.status_code}): {e.message}")
    except anthropic.APIConnectionError:
        sys.exit("Could not reach the Anthropic API. Check your connection.")
    show(args.home, args.away, args.date, pred, results)


if __name__ == "__main__":
    main()
