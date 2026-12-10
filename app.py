"""
Streamlit UI for the football prediction agent.

    streamlit run app.py

Predictions run in a separate process (predict.py --json) so every run sees the
latest data, and each one is saved to the track record automatically. This app
only shows predictions; it never places bets.
"""
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

import odds_api
import track
from team_names import all_teams, resolve_db_name

ROOT = Path(__file__).parent

st.set_page_config(page_title="Football Prediction Agent", page_icon="⚽", layout="wide")


# ----------------------------------------------------------------------------- helpers

@st.cache_data(ttl=1800, show_spinner="Loading upcoming fixtures…")
def upcoming():
    events, remaining = odds_api.upcoming_events()
    rows = []
    for ev in events:
        h, a = resolve_db_name(ev["home_team"]), resolve_db_name(ev["away_team"])
        if not (h and a):
            continue
        ko = dt.datetime.fromisoformat(ev["commence_time"].replace("Z", "+00:00"))
        rows.append({"home": h, "away": a, "kickoff": ko, "date": ko.date().isoformat(),
                     "label": f"{ko:%a %d %b %H:%M} UTC — {h} v {a}"})
    rows.sort(key=lambda r: r["kickoff"])
    return rows, remaining


def run_predict(home, away, date, news):
    cmd = [sys.executable, str(ROOT / "predict.py"), "--home", home, "--away", away,
           "--date", date, "--json"] + ([] if news else ["--no-news"])
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                          timeout=900)
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
    if not lines:
        raise RuntimeError((proc.stderr or proc.stdout or "no output").strip()[-1500:])
    data = json.loads(lines[-1])
    if "error" in data:
        raise RuntimeError(data["error"])
    return data


def pct(x):
    return f"{100 * x:.0f}%"


def show_result(d, home, away):
    p = d["prediction"]
    st.subheader(f"{home} v {away}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"{home} win", pct(p["home_win_prob"]))
    c2.metric("Draw", pct(p["draw_prob"]))
    c3.metric(f"{away} win", pct(p["away_win_prob"]))
    c4.metric("Confidence", p["confidence"].capitalize())

    mk = d["results"].get("get_market_odds", {})
    el = d["results"].get("get_elo_prediction", {})
    rows = [{"Source": "Agent", home: p["home_win_prob"], "Draw": p["draw_prob"], away: p["away_win_prob"]}]
    if "p_home" in mk:
        rows.append({"Source": f"Market ({mk['bookmaker_count']} bookmakers)",
                     home: mk["p_home"], "Draw": mk["p_draw"], away: mk["p_away"]})
    if "p_home" in el:
        rows.append({"Source": f"Elo (through {el['ratings_through']})",
                     home: el["p_home"], "Draw": el["p_draw"], away: el["p_away"]})
    tbl = pd.DataFrame(rows).set_index("Source")
    st.dataframe(tbl.style.format("{:.0%}"), use_container_width=True)
    if "p_home" not in mk:
        st.info(f"Market odds unavailable: {mk.get('note') or mk.get('error') or 'not queried'}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Team news**")
        for item in p["team_news"] or ["None found."]:
            st.markdown(f"- {item}")
        st.markdown("**Key factors**")
        for f in p["key_factors"]:
            st.markdown(f"- {f}")
    with right:
        st.markdown("**Rationale**")
        st.write(p["rationale"])
        st.markdown("**Caveats**")
        st.write(p["caveats"])

    for n in d["notes"]:
        st.warning(n)
    if d["news_sources"]:
        with st.expander(f"{len(d['news_sources'])} web pages consulted"):
            for s in d["news_sources"]:
                st.markdown(f"- [{s['title'] or s['url']}]({s['url']})")
    st.caption(f"Saved as prediction #{d['id']} · model {d['model']} · "
               "A prediction only. No bet is placed and any wagering decision is yours alone.")


# ----------------------------------------------------------------------------- layout

st.title("⚽ Football Prediction Agent")
st.caption("Premier League · Claude agent combining an Elo model, bookmaker odds and web team news. "
           "Predictions only; it never places bets.")

with st.sidebar:
    st.header("Settings")
    news = st.toggle("Search the web for team news", value=True,
                     help="Uses Claude's web search on the sites in news_sites.txt. "
                          "Slower and costs more, but it is the only source of injury information.")
    st.caption("Edit `news_sites.txt` to change which outlets are searched.")
    st.divider()
    try:
        _, remaining = upcoming()
        st.caption(f"Odds API requests left this month: {remaining or 'unknown'}")
    except Exception:
        pass
    if st.button("Refresh fixtures"):
        upcoming.clear()
        odds_api.CACHE_FILE.unlink(missing_ok=True)
        odds_api.upcoming_events.cache_clear()
        st.rerun()

tab_predict, tab_track = st.tabs(["Predict", "Track record"])

with tab_predict:
    mode = st.radio("Fixture", ["Upcoming fixtures", "Pick teams manually"], horizontal=True)
    home = away = date = None
    if mode == "Upcoming fixtures":
        try:
            fixtures, _ = upcoming()
        except Exception as e:
            fixtures = []
            st.error(f"Could not load fixtures: {e}")
        if fixtures:
            choice = st.selectbox("Match", fixtures, format_func=lambda r: r["label"])
            home, away, date = choice["home"], choice["away"], choice["date"]
    else:
        names = sorted(t[0] for t in all_teams())
        c1, c2, c3 = st.columns(3)
        home = c1.selectbox("Home team", names, index=names.index("Arsenal"))
        away = c2.selectbox("Away team", names, index=names.index("Chelsea"))
        date = c3.date_input("Match date", value=dt.date.today() + dt.timedelta(days=3)).isoformat()
        st.caption("Odds only exist for fixtures bookmakers have listed; others get no market data.")

    if home and away and st.button("Run prediction", type="primary", disabled=home == away):
        try:
            with st.spinner("The agent is researching the fixture (typically 1–3 minutes)…"):
                result = run_predict(home, away, date, news)
            st.session_state["last"] = (result, home, away)
        except Exception as e:
            st.error(f"Prediction failed: {e}")

    if "last" in st.session_state:
        st.divider()
        show_result(*st.session_state["last"])

with tab_track:
    c1, c2 = st.columns([1, 3])
    if c1.button("Update results"):
        with st.spinner("Downloading latest results and settling predictions…"):
            try:
                c2.success(track.update())
            except Exception as e:
                c2.error(f"Update failed: {e}")

    sc = track.scorecard()
    allp = track.load_predictions()
    m1, m2, m3 = st.columns(3)
    m1.metric("Predictions saved", len(allp))
    m2.metric("Settled", sc["settled"])
    m3.metric("Fully comparable", sc["scored"])

    if sc.get("metrics"):
        st.markdown("**Agent vs market vs Elo, on the same fixtures** (lower log loss / Brier is better)")
        mt = pd.DataFrame(sc["metrics"]).T.rename(
            columns={"log_loss": "Log loss", "brier": "Brier", "accuracy": "Accuracy"})
        st.dataframe(mt.style.format({"Log loss": "{:.4f}", "Brier": "{:.4f}", "Accuracy": "{:.0%}"}),
                     use_container_width=True)
        if sc["scored"] < 30:
            st.info(f"Only {sc['scored']} fixtures so far. Differences this small are mostly noise; "
                    "judge after 100+ settled predictions.")
    elif len(allp):
        st.info("No settled predictions yet. After matches are played, click **Update results**.")
    else:
        st.info("No predictions yet. Run one on the Predict tab; it is saved automatically.")

    if len(allp):
        view = allp[["id", "created_at", "home", "away", "fixture_date", "p_home", "p_draw",
                     "p_away", "confidence", "news_enabled", "outcome", "home_goals", "away_goals"]].copy()
        st.dataframe(
            view.style.format({"p_home": "{:.0%}", "p_draw": "{:.0%}", "p_away": "{:.0%}"}, na_rep="–"),
            use_container_width=True, hide_index=True)
