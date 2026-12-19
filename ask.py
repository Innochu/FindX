"""
Answer one follow-up question about a saved prediction and keep the exchange in predictions.db.

    echo "Why is the draw so low?" | python ask.py --id 7 [--search] [--json]

Each question is a paid Claude call, so questions are capped per match. No bet is ever placed.
"""
import argparse
import json
import sys

import anthropic
import pandas as pd

import agent
import track

MAX_QUESTIONS_PER_MATCH = 10
MAX_QUESTION_CHARS = 500


def context_of(row) -> dict:
    """The saved analysis, as handed to the model."""
    ctx = {"home": row["home"], "away": row["away"], "fixture_date": row["fixture_date"],
           "predicted_at": row["created_at"],
           "probabilities": {"home_win": row["p_home"], "draw": row["p_draw"], "away_win": row["p_away"]},
           "expected_goals": {"home": row["exp_home_goals"], "away": row["exp_away_goals"]},
           "confidence": row["confidence"], "key_factors": json.loads(row["key_factors"] or "[]"),
           "team_news": json.loads(row["team_news"] or "[]"), "rationale": row["rationale"],
           "caveats": row["caveats"]}
    if isinstance(row["outcome"], str):  # empty (NaN) until the match is played
        ctx["final_score"] = f"{int(row['home_goals'])}-{int(row['away_goals'])}"
    ctx["expected_goals"] = {k: None if pd.isna(v) else v for k, v in ctx["expected_goals"].items()}  # old rows have none
    return ctx


def ask(prediction_id: int, question: str, search: bool = False) -> dict:
    question = question.strip()
    if not question:
        raise ValueError("Type a question first.")
    if len(question) > MAX_QUESTION_CHARS:
        raise ValueError(f"Keep the question under {MAX_QUESTION_CHARS} characters.")
    rows = track.load_predictions()
    rows = rows[rows["id"] == prediction_id]
    if rows.empty:
        raise ValueError("That prediction no longer exists.")
    earlier = track.followups(prediction_id)
    if len(earlier) >= MAX_QUESTIONS_PER_MATCH:
        raise ValueError(f"This match has reached the limit of {MAX_QUESTIONS_PER_MATCH} questions.")
    answer, sources = agent.answer_followup(context_of(rows.iloc[0]),
                                            [(f["question"], f["answer"]) for f in earlier], question, search)
    track.save_followup(prediction_id, question, answer, sources)
    return {"answer": answer, "sources": sources}


def main():
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", type=int, required=True, help="prediction number")
    ap.add_argument("--search", action="store_true", help="let the agent search the web for newer news")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    try:
        out = ask(args.id, sys.stdin.read(), args.search)
    except anthropic.AnthropicError as e:
        out = {"error": f"Claude could not be reached: {e}"}
    except Exception as e:  # noqa: BLE001 - the page shows this message
        out = {"error": str(e)}
    if args.json:
        print(json.dumps(out))
    else:
        print(out.get("answer") or out.get("error"))


if __name__ == "__main__":
    main()
