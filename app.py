"""
Streamlit UI for the football prediction agent.

    streamlit run app.py

Predictions run in a separate process (predict.py --json) so every run sees the
latest data, and each one is saved to the track record automatically. This app
only shows predictions; it never places bets.
"""
import base64
import datetime as dt
import html as _html
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

import ask as followup
import crests
import jobs
import news as clubnews
import odds_api
import payouts
import slip as betslip
import goals
import track
from leagues import DEFAULT, LEAGUES
from team_names import all_teams, display, league_of, resolve_db_name

ROOT = Path(__file__).parent

CREATOR_NAME = "Chukwudi Innocent"
CREATOR_TITLE = "Creator & Developer"
CREATOR_PHOTO = ("creator.jpg", "creator.jpeg", "creator.png")  # optional: drop one in assets/

st.set_page_config(page_title="Football Prediction Agent", page_icon="⚽", layout="wide")


# ----------------------------------------------------------------------------- helpers

@st.cache_data(ttl=1800, show_spinner="Loading upcoming fixtures…")
def upcoming(league):
    events, remaining = odds_api.upcoming_events(league)
    rows = []
    for ev in events:
        h, a = resolve_db_name(ev["home_team"]), resolve_db_name(ev["away_team"])
        if not (h and a):
            continue
        ko = dt.datetime.fromisoformat(ev["commence_time"].replace("Z", "+00:00"))
        rows.append({"home": h, "away": a, "kickoff": ko, "date": ko.date().isoformat(),
                     "label": f"{ko:%a %d %b %H:%M} UTC — {display(h)} v {display(a)}"})
    rows.sort(key=lambda r: r["kickoff"])
    return rows, remaining


def set_league(widget_key):
    st.session_state["league"] = st.session_state[widget_key]


def league_picker(where, key, label="League"):
    """The league selector. It appears in the sidebar and on the Predict screen (the sidebar is
    hidden on phones); both show and change the same choice."""
    st.session_state.setdefault("league", DEFAULT)
    st.session_state[key] = st.session_state["league"]
    where.selectbox(label, list(LEAGUES), format_func=lambda c: LEAGUES[c]["name"], key=key,
                    on_change=set_league, args=(key,))
    return st.session_state["league"]


def pct(x):
    return f"{100 * x:.0f}%"


BETWAY_URL = "https://www.betway.com.ng/sport/soccer"  # plain link: no tracking tag, no bet data in it


def _slip():
    if "slip" not in st.session_state:
        st.session_state["slip"] = betslip.load()
    return st.session_state["slip"]


def toggle_bet(pid, idx, where):
    """A bet-row tick box changed. One pick per match: ticking a row replaces the earlier pick."""
    slip = _slip()
    if st.session_state.get(f"{where}leg_{pid}_{idx}"):
        slip[str(pid)] = {"site": st.session_state.get(f"{where}site_{pid}"), "idx": idx}
    elif slip.get(str(pid), {}).get("idx") == idx:
        slip.pop(str(pid))
    betslip.save(slip)


def clear_pick(pid):
    """The betting site changed, so prices changed: drop this match's pick rather than keep a stale one."""
    _slip().pop(str(pid), None)
    betslip.save(_slip())


def remove_leg(pid):
    _slip().pop(str(pid), None)
    betslip.save(_slip())


def clear_slip():
    _slip().clear()
    betslip.save(_slip())


def cell(column, label, value):
    """A table cell. Its label shows only on phones, where the header row is hidden."""
    column.markdown(f'<span class="mlab">{_html.escape(label)}: </span>{_html.escape(str(value))}',
                    unsafe_allow_html=True)


def show_summary():
    """The bet slip: every ticked bet, the combined odds and what each stake would return."""
    legs = betslip.resolve(_slip(), RUNS)
    st.markdown("#### 🧾 Bet summary")
    if not legs:
        st.info("No bets chosen yet. Open a predicted match, then tick the bets you like in its "
                "**What would come out** table. They are collected here with the combined odds.")
        return
    widths = [2.4, 3.2, 1.4, 0.8, 1.3, 1.0, 1.2]
    with st.container(key="tablehead_slip"):
        for c, h in zip(st.columns(widths), ["Match", "Bet", "Site", "Odds", "Agent's chance", "Result", ""]):
            c.markdown(f"**{h}**" if h else "")
    for leg in legs:
        with st.container(key=f"tablerow_slip_{leg['pid']}"):
            c = st.columns(widths, vertical_alignment="center")
            c[0].markdown(f"{leg['match']}  \n:gray[{leg['date']}]")
            if "missing" in leg:
                c[1].markdown(f":orange[{leg['missing']}]")
                c[2].markdown(leg["site"])
            else:
                c[1].markdown(leg["bet"])
                cell(c[2], "Site", leg["site"])
                cell(c[3], "Odds", f"{leg['odds']:.2f}")
                cell(c[4], "Chance", "–" if leg["chance"] is None else f"{100 * leg['chance']:.0f}%")
                c[5].markdown({"Won": "✅ Won", "Lost": "❌ Lost"}.get(leg["result"], "Pending"))
            c[6].button("✕ Remove", key=f"rm_{leg['pid']}", on_click=remove_leg, args=(leg["pid"],),
                        help="Remove this bet")

    t = betslip.totals(legs)
    if t["n"] == 0:
        st.warning("None of the chosen bets has odds any more. Remove them and pick again.")
        return
    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Bets (one per match)", t["n"])
    m2.metric("Total odds", f"{t['odds']:.2f}", help="The odds of every bet multiplied together.")
    m3.metric("Agent's chance every bet wins", "–" if t["chance"] is None else f"{100 * t['chance']:.0f}%",
              help="Each bet's chance multiplied together. All bets must win for the slip to pay.")
    if len(t["sites"]) == 1:
        st.caption(f"All odds are from **{t['sites'][0]}**.")

    st.markdown("**Choose the amount you would place on this combined bet**")
    choice = st.radio("Stake", list(payouts.STAKES) + ["Custom"], horizontal=True, key="slip_stake_choice",
                      format_func=lambda x: "Other amount" if x == "Custom" else payouts.money(x),
                      label_visibility="collapsed")
    if choice == "Custom":
        stake = int(st.number_input("Your stake (₦)", min_value=1, value=2000, step=100, key="slip_stake_custom"))
    else:
        stake = int(choice)
    back = payouts.payout(stake, t["odds"])
    r1, r2, r3 = st.columns(3)
    r1.metric("Your stake", payouts.money(stake))
    r2.metric("Return if every bet wins", payouts.money(back),
              help=f"{payouts.money(stake)} x total odds {t['odds']:.2f}. This includes your stake back.")
    r3.metric("Profit if every bet wins", f"+{payouts.money(back - stake)}")
    if t["chance"] is not None:
        st.caption(f"The agent rates the chance of every bet winning at about **{100 * t['chance']:.0f}%**. "
                   "If any one bet loses, you lose the whole stake.")
    st.link_button("Open Betway to place this bet ↗", BETWAY_URL, type="primary",
                   help="Opens Betway Nigeria's football page in a new tab. Nothing is sent from this app.")
    st.caption("You add the selections and confirm the stake yourself on Betway; this app never places bets. "
               "Betway Nigeria sets its own prices, which can differ from the odds shown here, so check the "
               "odds on the slip there before you confirm.")

    st.markdown("**The same bet at the other stakes**")
    st.dataframe(pd.DataFrame(betslip.stake_rows(t["odds"])), width="stretch", hide_index=True)

    if t["status"] == "Lost":
        st.error("This slip lost: at least one of the bets did not win, so nothing is paid back.")
    elif t["status"] == "Won":
        st.success("Every bet won.")
    if len(t["sites"]) > 1:
        st.warning(f"These bets use different betting sites ({', '.join(t['sites'])}). A combined bet has to "
                   "be placed at a single site, so choose the same site on every match.")
    if t["has_estimate"]:
        st.caption("The total includes at least one **(est.)** combined price, which is a ceiling: "
                   "the site's own price for that bet is usually lower.")
    st.caption("One bet per match, as betting sites require for combined bets. If any single bet loses, "
               "the whole slip loses. For information only: this app never places bets, and you should only "
               "stake what you can afford to lose.")
    st.button("Clear all", on_click=clear_slip)


def fetch_bet_odds(pid, home, away, date):
    try:
        with st.spinner("Asking the betting sites for their prices (uses 3 Odds API credits)…"):
            snap = odds_api.bet_markets(home, away, dt.date.fromisoformat(date))
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not load betting odds: {e}")
        return
    if snap is None:
        st.warning("The odds feed doesn't list this fixture (it may already have kicked off).")
        return
    track.save_bet_odds(pid, snap)
    st.rerun()


def show_bets(d, home, away, where):
    """What a stake would return on common bets, from a betting site's odds (information only)."""
    p = d["prediction"]
    snap, pid, date = d.get("bet_odds"), d["id"], d.get("fixture_date")
    st.markdown("#### 💵 What would come out")
    upcoming_match = bool(date) and date >= dt.date.today().isoformat()

    if snap:
        side = payouts.pick_side(p["home_win_prob"], p["away_win_prob"])
        team = display(home if side == "home" else away)
        sites = payouts.usable_bookmakers(snap, side)
        if sites:
            site = st.selectbox("Betting site", sites, index=payouts.default_bookmaker(sites),
                                key=f"{where}site_{pid}", on_change=clear_pick, args=(pid,))
            bets = payouts.build_bets(snap, site, side, team, p["home_win_prob"], p["draw_prob"],
                                      p["away_win_prob"], p.get("expected_home_goals"),
                                      p.get("expected_away_goals"))
            rows = payouts.table_rows(bets)
            picked = _slip().get(str(pid))
            widths = [0.6, 3.3, 0.8, 1.2, 1.7, 1.7, 1.7, 1.7]
            heads = ["Add"] + list(rows[0].keys())
            with st.container(key=f"tablehead_{where}{pid}"):
                for c, h in zip(st.columns(widths), heads):
                    c.markdown(f"**{h}**")
            for i, row in enumerate(rows):
                with st.container(key=f"tablerow_{where}{pid}_{i}"):
                    c = st.columns(widths, vertical_alignment="center")
                    # the slip is the single source of truth; widget state is re-derived from it every run
                    key = f"{where}leg_{pid}_{i}"
                    st.session_state[key] = bool(picked and picked["idx"] == i and picked["site"] == site)
                    c[0].checkbox("Add to bet summary", key=key, on_change=toggle_bet,
                                  args=(pid, i, where), disabled=not upcoming_match, label_visibility="collapsed")
                    for col, name, val in zip(c[1:], row.keys(), row.values()):
                        if name == "Bet":
                            col.markdown(val)
                        else:
                            cell(col, name, val)
            if upcoming_match:
                st.caption("Tick a bet to add it to the **Summary** (one bet per match; ticking another replaces it).")
            else:
                st.caption("This match has already been played, so its bets can't be added to the summary.")
            st.caption(
                f"Each amount is the **total paid back if the bet wins**, with your profit in brackets. "
                f"If it loses you lose the stake. The bets are for {team}, the side the agent rates likelier to win. "
                "**(est.)** rows multiply the two prices; the site's own price for the combination is usually lower, "
                "so treat those as a ceiling. Odds are from UK listings of these sites; Nigerian sites such as Bet9ja "
                f"or SportyBet set their own prices, so check there before you bet. Odds captured {snap['fetched_at'].replace('T', ' ')}"
                " and they change.")
        else:
            st.info("No betting site listed all of these markets for this match.")
        if upcoming_match and st.button("Refresh odds (uses 3 Odds API credits)", key=f"{where}refresh_{pid}"):
            fetch_bet_odds(pid, d["home"], d["away"], date)
    else:
        st.caption("No betting odds were saved with this prediction.")
        if upcoming_match and st.button("Load betting odds now (uses 3 Odds API credits)", key=f"{where}load_{pid}"):
            fetch_bet_odds(pid, d["home"], d["away"], date)
    st.caption("For information only. This app never places bets, and betting always carries a risk "
               "of losing your stake, so only stake what you can afford to lose.")


def show_followups(pid, where):
    """Ask the agent about a predicted match. Each answer is a paid Claude call, saved with the prediction."""
    st.markdown("#### 💬 Ask the agent about this match")
    asked = track.followups(pid)
    for f in asked:
        with st.chat_message("user"):
            st.markdown(f["question"].replace("$", "\\$"))
        with st.chat_message("assistant"):
            st.markdown(f["answer"].replace("$", "\\$"))
            if f["sources"]:
                st.caption("Sources: " + " · ".join(
                    f"[{_html.escape(x['title'] or x['url']).replace('[', '(').replace(']', ')')}]({x['url']})"
                    for x in f["sources"][:5] if x["url"].startswith(("https://", "http://"))))
    error = st.session_state.pop(f"ask_error_{pid}", None)
    if error:
        st.error(error)
    left = followup.MAX_QUESTIONS_PER_MATCH - len(asked)
    if left <= 0:
        st.caption(f"This match has reached its limit of {followup.MAX_QUESTIONS_PER_MATCH} questions.")
        return
    with st.form(f"{where}ask_{pid}", clear_on_submit=True, border=False):
        question = st.text_input("Your question", max_chars=followup.MAX_QUESTION_CHARS,
                                 placeholder="e.g. Why is the draw so unlikely?", key=f"{where}q_{pid}")
        search = st.checkbox("Also search the web for newer news (slower, costs more)", key=f"{where}web_{pid}")
        sent = st.form_submit_button("Ask the agent", type="primary")
    st.caption(f"Answers explain the football; the agent gives no betting advice. {left} question"
               f"{'s' if left != 1 else ''} left for this match. Each one is a paid Claude call.")
    if sent and question.strip():
        with st.spinner("The agent is thinking…"):
            cmd = [sys.executable, str(ROOT / "ask.py"), "--id", str(pid), "--json"] + (["--search"] if search else [])
            try:
                proc = subprocess.run(cmd, cwd=ROOT, input=question, capture_output=True, text=True,
                                      encoding="utf-8", timeout=300)
                lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
                out = json.loads(lines[-1]) if lines else {"error": (proc.stderr or "No answer came back.")[-600:]}
            except subprocess.TimeoutExpired:
                out = {"error": "That took too long. Try again, or ask without the web search."}
        if "error" in out:
            st.session_state[f"ask_error_{pid}"] = out["error"]
        st.rerun()


def show_result(d, home, away, final=None, where="p"):
    """Show a prediction. `final` = (home_goals, away_goals) once the match has been played."""
    p = d["prediction"]
    hn, an = display(home), display(away)  # the names people see; home/away stay as the database knows them
    st.markdown(matchup_html(home, away, 72), unsafe_allow_html=True)
    has_goals = p.get("expected_home_goals") is not None
    if has_goals:
        n_min, n_chance = goals.min_goals(p["expected_home_goals"], p["expected_away_goals"])
    if final is not None:
        hg, ag = final
        msg = f"**Full time: {hn} {hg} – {ag} {an}**"
        if has_goals:
            msg += (f"  ·  the agent's goals call was **{n_min}+** and the match had {hg + ag}: "
                    f"{'✅ correct' if hg + ag >= n_min else '❌ missed'}")
        st.success(msg)

    with st.container(key=f"pairs_odds_{where}{d['id']}"):  # two per row on phones
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(f"{hn} win", pct(p["home_win_prob"]))
        c2.metric("Draw", pct(p["draw_prob"]))
        c3.metric(f"{an} win", pct(p["away_win_prob"]))
        c4.metric("Confidence", p["confidence"].capitalize())

    if has_goals:
        with st.container(key=f"pairs_goals_{where}{d['id']}"):
            g1, g2, g3 = st.columns(3)
            g1.metric(f"{hn} likely goals", f"{int(p['expected_home_goals'] + 0.5)}")
            g2.metric(f"{an} likely goals", f"{int(p['expected_away_goals'] + 0.5)}")
            g3.metric("Goals in the match", f"{n_min}+", delta=f"{100 * n_chance:.0f}% chance", delta_color="off",
                      help="At least this many goals in total (both teams together). Most matches have 2 to 3.")
    else:
        st.caption("Made before goal estimates were added, so this prediction has no goals call.")

    tbl = pd.DataFrame([{"Source": "Agent", hn: p["home_win_prob"], "Draw": p["draw_prob"],
                         an: p["away_win_prob"]}]).set_index("Source")
    st.dataframe(tbl.style.format("{:.0%}"), width="stretch")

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
            for src in d["news_sources"]:
                st.markdown(f"- [{src['title'] or src['url']}]({src['url']})")
    show_followups(d["id"], where)
    show_bets(d, home, away, where)
    when = f"Predicted {d['saved_at'].replace('T', ' ')} · " if d.get("saved_at") else "Saved "
    st.caption(f"{when}as prediction #{d['id']} · model {d['model']} · "
               "A prediction only. No bet is placed and any wagering decision is yours alone.")


def show_saved(row, where="p"):
    """Re-display a stored prediction (row of track.latest_runs) with its full analysis."""
    d = {"prediction": {
            "home_win_prob": row["p_home"], "draw_prob": row["p_draw"], "away_win_prob": row["p_away"],
            "confidence": row["confidence"],
            "expected_home_goals": row["exp_home_goals"], "expected_away_goals": row["exp_away_goals"],
            "key_factors": json.loads(row["key_factors"] or "[]"),
            "team_news": json.loads(row["team_news"] or "[]"),
            "rationale": row["rationale"] or "", "caveats": row["caveats"] or ""},
         "notes": [], "news_sources": json.loads(row["sources"] or "[]"),
         "id": int(row["id"]), "model": row["model"], "saved_at": row["created_at"],
         "home": row["home"], "away": row["away"], "fixture_date": row["fixture_date"],
         "bet_odds": json.loads(row["bet_odds"]) if isinstance(row.get("bet_odds"), str) else None}
    if pd.isna(row["exp_home_goals"]):  # predicted before goal estimates existed: no goals call stored
        d["prediction"]["expected_home_goals"] = d["prediction"]["expected_away_goals"] = None
    final = None if pd.isna(row["outcome"]) else (int(row["home_goals"]), int(row["away_goals"]))
    show_result(d, row["home"], row["away"], final, where)


CSS = """<style>
:root { --line: rgba(255,255,255,.14); }
[data-testid="stSidebar"] {
  background: repeating-linear-gradient(180deg, #0e2a19 0 56px, #11321e 56px 112px);
  border-right: 3px solid #1c5b35; }
[data-testid="stSidebar"] > div:first-child { background: transparent; }
[data-testid="stSidebar"] .stButton button { border-radius: 10px; font-size: 12px; min-height: 30px; padding: 2px 8px;
  background: rgba(34,197,94,.12); border: 1px solid rgba(134,239,172,.45); color: #d1fae5; }
[data-testid="stSidebar"] .stButton button:hover { background: #22c55e; color: #052e16; border-color: #22c55e; }
.brand { text-align: center; padding: 14px 8px 12px; border-radius: 14px; margin-bottom: 14px;
  background: linear-gradient(135deg, #166534, #15803d 60%, #22c55e); border: 1px solid rgba(255,255,255,.2);
  box-shadow: 0 4px 18px rgba(0,0,0,.35); }
.brand .ball { font-size: 34px; line-height: 1; }
.brand .name { font-weight: 800; letter-spacing: .09em; font-size: 14px; text-transform: uppercase; margin-top: 4px; color: #fff; }
.brand .tag { font-size: 11px; color: #eafff1; opacity: .85; }
.week-h { font-weight: 700; letter-spacing: .14em; font-size: 12px; text-transform: uppercase; color: #86efac; margin: 4px 2px 0; }
.day { font-size: 12px; color: #a7f3d0; opacity: .9; margin: 12px 2px 5px; border-bottom: 1px dashed var(--line); padding-bottom: 2px; }
.fx { display: flex; align-items: center; justify-content: space-between; gap: 6px; padding: 8px 10px; margin-bottom: 4px;
  background: rgba(0,0,0,.30); border: 1px solid var(--line); border-radius: 12px; }
.fx .t { display: flex; align-items: center; gap: 6px; font-weight: 700; font-size: 13px; }
.fx .vs { opacity: .6; font-weight: 500; font-size: 11px; }
.fx { flex-wrap: wrap; }
.fx .doneline { flex-basis: 100%; }
.fx .done { display: inline-block; white-space: nowrap; background: #166534; color: #bbf7d0;
  border-radius: 8px; font-size: 10px; font-weight: 700; padding: 1px 8px; letter-spacing: .03em; }
.fx .busy { display: inline-block; white-space: nowrap; background: #78350f; color: #fde68a;
  border-radius: 8px; font-size: 10px; font-weight: 700; padding: 1px 8px; letter-spacing: .03em; }
.fx .fail { display: inline-block; white-space: nowrap; background: #7f1d1d; color: #fecaca;
  border-radius: 8px; font-size: 10px; font-weight: 700; padding: 1px 8px; letter-spacing: .03em; }
.fx .ko { font-size: 11px; opacity: .8; white-space: nowrap; }
.crest { display: inline-flex; align-items: center; justify-content: center; flex: none; border-radius: 50%;
  background: rgba(255,255,255,.94); box-shadow: 0 1px 4px rgba(0,0,0,.45); }
.crest img { width: 78%; height: 78%; object-fit: contain; }
.crest.init { color: #fff; font-weight: 800; }
.hero { border-radius: 18px; padding: 20px 26px; margin-bottom: 14px; color: #fff;
  border: 1px solid rgba(255,255,255,.2); box-shadow: 0 6px 24px rgba(0,0,0,.35);
  background: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 800 120' preserveAspectRatio='none'><g fill='none' stroke='white' stroke-opacity='.2' stroke-width='2'><line x1='400' y1='0' x2='400' y2='120'/><circle cx='400' cy='60' r='38'/><rect x='1' y='25' width='90' height='70'/><rect x='709' y='25' width='90' height='70'/></g></svg>") center/100% 100% no-repeat,
              linear-gradient(120deg, #14532d, #166534 55%, #22c55e); }
.hero h1 { margin: 0; padding: 0; font-size: 30px; font-weight: 800; letter-spacing: .01em; color: #fff; }
.hero p { margin: 4px 0 0; font-size: 14px; color: #dcfce7; }
.matchup { display: flex; align-items: center; justify-content: center; gap: 28px; padding: 18px 10px; margin: 6px 0 12px;
  border-radius: 16px; border: 1px solid var(--line);
  background: radial-gradient(ellipse at center, rgba(34,197,94,.20), rgba(0,0,0,.25) 72%); }
.matchup .side { display: flex; flex-direction: column; align-items: center; gap: 8px; min-width: 150px; }
.matchup .tname { font-weight: 800; font-size: 20px; text-align: center; }
.matchup .vsbig { font-weight: 900; font-size: 22px; color: #86efac; text-align: center; }
.matchup .sub { font-size: 12px; font-weight: 500; color: #e6f4ea; opacity: .75; margin-top: 2px; }
.maker { display: flex; align-items: center; gap: 12px; padding: 11px 12px; margin-bottom: 14px; border-radius: 14px;
  background: linear-gradient(135deg, rgba(250,204,21,.16), rgba(0,0,0,.35) 60%); border: 1px solid rgba(250,204,21,.45); }
.maker .face { flex: none; width: 60px; height: 60px; border-radius: 50%; display: flex; align-items: center;
  justify-content: center; overflow: hidden; font-weight: 800; font-size: 17px; color: #422006;
  background: linear-gradient(135deg, #fde68a, #f59e0b); box-shadow: 0 0 0 2px rgba(253,230,138,.55); }
.maker .face img { width: 100%; height: 100%; object-fit: cover; }
.maker .by { font-size: 9px; letter-spacing: .18em; text-transform: uppercase; color: #fde68a; }
.maker .who { font-weight: 800; font-size: 14px; color: #fff; line-height: 1.25; }
.maker .role { font-size: 11px; color: #d1fae5; opacity: .8; }
.hero .byline { display: inline-block; margin-top: 10px; padding: 3px 12px; border-radius: 999px; font-size: 12px;
  background: rgba(0,0,0,.28); border: 1px solid rgba(253,230,138,.55); color: #fef3c7; }
.hero .byline b { color: #fff; }
.clubhead { display: flex; align-items: center; gap: 14px; margin: 6px 0 4px; font-size: 22px; font-weight: 800; }
a.story { display: flex; gap: 14px; align-items: flex-start; padding: 12px 14px; margin-bottom: 10px; border-radius: 12px;
  border: 1px solid var(--line); background: rgba(0,0,0,.25); text-decoration: none !important; color: inherit !important; }
a.story:hover { border-color: #22c55e; background: rgba(34,197,94,.10); }
a.story img { width: 128px; height: 72px; object-fit: cover; border-radius: 8px; flex: none; }
a.story .h { font-weight: 700; font-size: 15px; line-height: 1.35; color: #fff; }
a.story .s { font-size: 13px; opacity: .8; margin-top: 3px; }
a.story .m { font-size: 11px; color: #86efac; margin-top: 5px; }
.mlab { display: none; }
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] { padding-left: .8rem; padding-right: .8rem; }
  .hero { padding: 14px 16px; border-radius: 14px; }
  .hero h1 { font-size: 21px; line-height: 1.25; }
  .hero p { font-size: 12px; }
  .matchup { gap: 8px; padding: 14px 6px; }
  .matchup .side { min-width: 0; flex: 1 1 0; }
  .matchup .tname { font-size: 15px; line-height: 1.25; }
  .matchup .vsbig { font-size: 17px; flex: 0 0 auto; max-width: 86px; }
  .clubhead { font-size: 18px; }
  a.story { gap: 10px; padding: 10px; }
  a.story img { width: 84px; height: 56px; }
  a.story .h { font-size: 14px; }
  a.story .s { display: none; }
  /* probabilities and goals: two boxes per row instead of one long column */
  [class*="st-key-pairs_"] [data-testid="stHorizontalBlock"] { flex-direction: row; flex-wrap: wrap; gap: .5rem; }
  [class*="st-key-pairs_"] [data-testid="stColumn"] { flex: 1 1 calc(50% - .5rem); width: auto; min-width: 0; }
  /* bet tables: each row becomes a card with labelled values */
  [class*="st-key-tablehead_"] { display: none; }
  [class*="st-key-tablerow_"] { border: 1px solid var(--line); border-radius: 12px; padding: 10px 12px; }
  [class*="st-key-tablerow_"] [data-testid="stHorizontalBlock"] { flex-direction: row; flex-wrap: wrap; gap: .15rem .8rem; }
  [class*="st-key-tablerow_"] [data-testid="stColumn"] { flex: 1 1 calc(50% - .8rem); width: auto; min-width: 0; }
  [class*="st-key-tablerow_"] [data-testid="stColumn"]:nth-child(-n+2) { flex-basis: 100%; }
  [class*="st-key-tablerow_p"] [data-testid="stColumn"]:first-child,
  [class*="st-key-tablerow_t"] [data-testid="stColumn"]:first-child { flex: 0 0 2rem; }
  [class*="st-key-tablerow_p"] [data-testid="stColumn"]:nth-child(2),
  [class*="st-key-tablerow_t"] [data-testid="stColumn"]:nth-child(2) { flex: 1 1 calc(100% - 3rem); font-weight: 700; }
  .mlab { display: inline; opacity: .65; font-size: 12px; }
}
.signoff { text-align: center; font-size: 12px; opacity: .7; margin-top: 30px; padding-top: 12px;
  border-top: 1px solid var(--line); }
</style>"""


def matchup_html(home, away, size=64, sub=""):
    esc = _html.escape
    return ('<div class="matchup">'
            f'<div class="side">{crests.badge_html(home, size)}<div class="tname">{esc(display(home))}</div></div>'
            f'<div class="vsbig">VS<div class="sub">{esc(sub)}</div></div>'
            f'<div class="side">{crests.badge_html(away, size)}<div class="tname">{esc(display(away))}</div></div>'
            '</div>')


def pick_fixture(label, home, away, date, start):
    """Sidebar click: open that match and, if it still needs a prediction, queue it in the background.
    Other predictions already running keep running, so any number of matches can be started."""
    st.session_state["fixture_mode"] = "Upcoming fixtures"
    st.session_state["league"] = league_of(home)
    st.session_state[f"match_label_{league_of(home)}"] = label
    st.session_state["main_tabs"] = "Predict"   # jump to the Predict tab
    if start:
        jobs.start(home, away, date, news=True)
        st.session_state["just_picked"] = f"Predicting {label}. It runs in the background, so you can start more matches."
    else:
        st.session_state["just_picked"] = None


def week_fixtures(rows, days=7, fallback=8):
    """Fixtures in the next `days` days (or the next few if none fall in that window)."""
    now = dt.datetime.now(dt.timezone.utc)
    soon = [r for r in rows if now - dt.timedelta(hours=3) <= r["kickoff"] <= now + dt.timedelta(days=days)]
    return soon or [r for r in rows if r["kickoff"] >= now][:fallback]



def creator_card():
    """Sidebar signature card. Shows assets/creator.jpg|png if present, otherwise initials."""
    photo = next((ROOT / "assets" / n for n in CREATOR_PHOTO if (ROOT / "assets" / n).exists()), None)
    if photo:
        kind = "png" if photo.suffix == ".png" else "jpeg"
        data = base64.b64encode(photo.read_bytes()).decode()
        face = f'<img src="data:image/{kind};base64,{data}" alt="{_html.escape(CREATOR_NAME)}">'
    else:
        face = _html.escape("".join(w[0] for w in CREATOR_NAME.split())[:2].upper())
    return (f'<div class="maker"><div class="face">{face}</div><div>'
            f'<div class="by">Created by</div><div class="who">{_html.escape(CREATOR_NAME)}</div>'
            f'<div class="role">{_html.escape(CREATOR_TITLE)}</div></div></div>')


@st.cache_data(ttl=3600, show_spinner="Loading clubs…")
def league_clubs(code):
    return clubnews.clubs(code)


@st.cache_data(ttl=600, show_spinner="Fetching the latest news…")
def club_news(code, club_name):
    club = next(c for c in clubnews.clubs(code) if c["name"] == club_name)
    return clubnews.fetch(code, club)


def club_badge(club, size=56):
    if (club["logo"] or "").startswith("https://"):
        return (f'<span class="crest" style="width:{size}px;height:{size}px">'
                f'<img src="{_html.escape(club["logo"])}" alt=""></span>')
    return (f'<span class="crest init" style="width:{size}px;height:{size}px;background:{_html.escape(club["color"])};'
            f'font-size:{size // 3}px">{_html.escape(club["abbr"][:3])}</span>')


def news_card(a):
    """One story. The text comes from other sites, so every value is escaped."""
    def esc(text):
        return _html.escape(" ".join(str(text).split()))  # one line: a blank line would break the HTML block

    when = f" · {a['published']:%a %d %b, %H:%M} UTC" if a["published"] else ""
    img = f'<img src="{esc(a["image"])}" alt="" loading="lazy">' if (a["image"] or "").startswith("https://") else ""
    return (f'<a class="story" href="{esc(a["link"])}" target="_blank" rel="noopener noreferrer">{img}<div>'
            f'<div class="h">{esc(a["title"])}</div><div class="s">{esc(a["summary"])}</div>'
            f'<div class="m">{esc(a["source"])}{when}</div></div></a>')


def show_club_news():
    c1, c2 = st.columns(2)
    league = c1.selectbox("Choose a league", list(clubnews.LEAGUES), key="news_league")
    code = clubnews.LEAGUES[league]
    by_name = {c["name"]: c for c in league_clubs(code)}
    if not by_name:
        league_clubs.clear()  # try again next time rather than remembering the failure
        st.warning("Could not load the clubs for this league right now. Try again in a moment.")
        return
    name = c2.selectbox("Choose a club", list(by_name), key=f"news_club_{code}")  # each league keeps its choice
    st.markdown(f'<div class="clubhead">{club_badge(by_name[name])}<span>{_html.escape(name)}: latest news</span></div>',
                unsafe_allow_html=True)
    if st.button("Refresh news"):
        club_news.clear()
    items, problems = club_news(code, name)
    for p in problems:
        st.warning(f"Could not load one news source. {p}")
    if not items:
        st.info(f"No recent headline names {name}.")
        return
    # the outer <div> matters: without it Markdown treats the first <a> as inline text and breaks the card apart
    st.markdown('<div class="stories">' + "".join(news_card(a) for a in items) + "</div>", unsafe_allow_html=True)
    st.caption(f"{len(items)} recent stories with {name} in the headline, newest first, from Google News, ESPN and "
               "BBC Sport. Click one to read it on the publisher's site. Browsing news makes no Claude calls and "
               "uses no odds credits.")


# ----------------------------------------------------------------------------- layout

st.markdown(CSS, unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>⚽ Football Prediction Agent</h1>'
            f'<p>{" · ".join(l["name"] for l in LEAGUES.values())}. Claude agent combining an Elo model, '
            'bookmaker odds and web team news. '
            'Predictions only; it never places bets.</p>'
            f'<div class="byline">Designed &amp; built by <b>{_html.escape(CREATOR_NAME)}</b></div></div>',
            unsafe_allow_html=True)

JOBS = jobs.snapshot()  # one consistent view of every background prediction for this whole run
_msg = st.session_state.pop("just_picked", None)
if _msg:
    st.toast(_msg, icon="⚽")
for _k, _j in JOBS.items():  # announce predictions that finished since the last run of this page
    _was = st.session_state.get("jobs_prev", {}).get(_k, {}).get("state")
    if _was in jobs.ACTIVE and _j["state"] == "done":
        st.toast(f"Prediction ready: {_j['label']}", icon="✅")
    elif _was in jobs.ACTIVE and _j["state"] == "failed":
        st.toast(f"Prediction failed: {_j['label']}", icon="⚠️")
st.session_state["jobs_prev"] = JOBS


RUNS = track.latest_runs()

with st.sidebar:
    st.markdown('<div class="brand"><div class="ball">⚽</div><div class="name">Matchday Agent</div>'
                '<div class="tag">Predictions only · no bets placed</div></div>', unsafe_allow_html=True)
    st.markdown(creator_card(), unsafe_allow_html=True)
    st.markdown('<div class="week-h">This week</div>', unsafe_allow_html=True)
    side_league = league_picker(st, "side_league")
    try:
        week, _ = upcoming(side_league)
        week = week_fixtures(week)
    except Exception:
        week = []
        st.caption("Fixtures unavailable right now.")
    last_day = None
    for n, r in enumerate(week):
        if r["date"] != last_day:
            last_day = r["date"]
            st.markdown(f'<div class="day">{r["kickoff"]:%A %d %b}</div>', unsafe_allow_html=True)
        done = track.find_prediction(r["home"], r["away"], r["date"], RUNS) is not None
        job = JOBS.get(jobs.key(r["home"], r["away"], r["date"]))
        if done:
            tag, label, start = '<span class="done">✓ Predicted</span>', "View prediction", False
        elif job and job["state"] in jobs.ACTIVE:
            tag = f'<span class="busy">⏳ {"Waiting" if job["state"] == "queued" else "Predicting…"}</span>'
            label, start = "View progress", False
        elif job and job["state"] == "failed":
            tag, label, start = '<span class="fail">⚠ Failed</span>', "Try again", True
        else:
            tag, label, start = "", "Predict this match", True
        st.markdown(
            '<div class="fx"><div class="t">'
            f'{crests.badge_html(r["home"], 26)}<span>{crests.info(r["home"])["abbr"]}</span>'
            f'<span class="vs">v</span><span>{crests.info(r["away"])["abbr"]}</span>{crests.badge_html(r["away"], 26)}'
            f'</div><div class="ko">{r["kickoff"]:%H:%M}</div>'
            f'{"<div class=doneline>" + tag + "</div>" if tag else ""}</div>', unsafe_allow_html=True)
        st.button(label, key=f"pick_{n}", on_click=pick_fixture,
                  args=(r["label"], r["home"], r["away"], r["date"], start), width="stretch")

tab_predict, tab_track, tab_news = st.tabs(["Predict", "Track record", "Club news"], key="main_tabs",
                                           on_change="rerun")

def predict_screen(mode):
        league = league_picker(st, "main_league")
        home = away = date = None
        sub = ""
        if mode == "Upcoming fixtures":
            try:
                fixtures, _ = upcoming(league)
            except Exception as e:
                fixtures = []
                st.error(f"Could not load fixtures: {e}")
            if fixtures:
                by_label = {r["label"]: r for r in fixtures}
                # labels must never change: the browser remembers the chosen match by its text, so adding
                # a mark such as ✓ once it is predicted would jump the page back to the first match
                label = st.selectbox("Match", list(by_label), key=f"match_label_{league}")
                choice = by_label[label]
                home, away, date = choice["home"], choice["away"], choice["date"]
                sub = f"{choice['kickoff']:%a %d %b · %H:%M} UTC"
        else:
            names = sorted((t[0] for t in all_teams(league)), key=display)
            first, second = (names.index("Arsenal"), names.index("Chelsea")) if league == DEFAULT else (0, 1)
            c1, c2, c3 = st.columns(3)
            home = c1.selectbox("Home team", names, index=first, format_func=display, key=f"home_{league}")
            away = c2.selectbox("Away team", names, index=second, format_func=display, key=f"away_{league}")
            date = c3.date_input("Match date", value=dt.date.today() + dt.timedelta(days=3)).isoformat()
            st.caption("Odds only exist for fixtures bookmakers have listed; others get no market data.")
            sub = f"{dt.date.fromisoformat(date):%a %d %b}"

        existing = track.find_prediction(home, away, date, RUNS) if home and away else None
        if existing is not None:
            # already predicted: show the saved analysis; the match is not predicted a second time
            st.info(f"Already predicted on {existing['created_at'].replace('T', ' ')}. Each match is predicted "
                    "once, so here is the saved analysis.")
            _job = JOBS.get(jobs.key(home, away, date))
            if _job and _job["state"] == "done":
                for note in _job["notes"]:
                    st.warning(note)
            show_saved(existing, "p")
        elif home and away:
            st.markdown(matchup_html(home, away, 72, sub), unsafe_allow_html=True)
            job = JOBS.get(jobs.key(home, away, date))
            if job and job["state"] in jobs.ACTIVE:
                if job["state"] == "queued":
                    st.info(f"⏳ **Waiting for a free slot.** {jobs.MAX_PARALLEL} predictions run at once; "
                            "this one starts as soon as another finishes.")
                else:
                    st.info(f"⏳ **The agent is researching {display(home)} v {display(away)}** (started {job['started'][11:]}). "
                            "It usually takes 1 to 3 minutes. You can leave this page open and click other "
                            "matches in the sidebar: they all run at the same time, and each result appears "
                            "here when it is ready.")
            else:
                if job and job["state"] == "failed":
                    st.error(f"The last attempt failed: {job['error']}")
                news = st.toggle("Search the web for team news", value=True,
                                 help="Uses Claude's web search on the sites in news_sites.txt. "
                                      "Slower and costs more, but it is the only source of injury information.")
                if st.button("Try again" if job and job["state"] == "failed" else "Run prediction", type="primary", disabled=home == away):
                    jobs.start(home, away, date, news)
                    st.rerun()  # shows the progress card straight away


with tab_predict:
    _slip()  # load the saved bet slip once per session
    mode = st.radio("Fixture", ["Upcoming fixtures", "Pick teams manually", "Summary"], horizontal=True,
                    key="fixture_mode")  # fixed labels: a changing label would reset the radio
    if mode == "Summary":
        show_summary()
    else:
        if _slip():
            st.caption(f"🧾 {len(_slip())} bet{'s' if len(_slip()) != 1 else ''} in your **Summary**")
        predict_screen(mode)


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
    m1.metric("Fixtures predicted", len(track.fixture_view()))
    m2.metric("Settled", sc["settled"])
    m3.metric("Scored", sc["scored"])

    if sc.get("metrics"):
        st.markdown("**Agent scorecard** (lower log loss / Brier is better)")
        mt = pd.DataFrame(sc["metrics"]).T.loc[["agent"]].rename(
            index={"agent": "Agent"},
            columns={"log_loss": "Log loss", "brier": "Brier", "accuracy": "Accuracy"})
        st.dataframe(mt.style.format({"Log loss": "{:.4f}", "Brier": "{:.4f}", "Accuracy": "{:.0%}"}),
                     width="stretch")
        if "goals" in sc:
            g = sc["goals"]
            st.markdown(f"**Total goals** ({g['n']} games): the agent's estimate is off by "
                        f"**{g['mae_total']:.2f}** goals on average; always guessing the league "
                        f"average would be off by {g['baseline_mae_total']:.2f}.")
        if sc["scored"] < 30:
            st.info(f"Only {sc['scored']} fixtures so far. Differences this small are mostly noise; "
                    "judge after 100+ settled predictions.")
    elif len(allp):
        st.info("No settled predictions yet. After matches are played, click **Update results**.")
    else:
        st.info("No predictions yet. Run one on the Predict tab; it is saved automatically.")

    if len(allp):
        st.caption("Probabilities read Home / Draw / Away. If a fixture was predicted more than once, "
                   "only the latest run is shown.")
        st.dataframe(track.fixture_view(), width="stretch", hide_index=True)

        def _opt(i):
            r = RUNS.iloc[i]
            score = "" if pd.isna(r["outcome"]) else f"  ·  full time {int(r['home_goals'])}–{int(r['away_goals'])}"
            return f"{r['fixture_date']}  {display(r['home'])} v {display(r['away'])}{score}"

        st.markdown("**Open the full analysis for a match** (before or after it has been played)")
        pick = st.selectbox("Match", [None] + list(range(len(RUNS))), index=0, label_visibility="collapsed",
                            format_func=lambda i: "Choose a match…" if i is None else _opt(i),
                            key="track_pick")
        if pick is not None:
            st.divider()
            show_saved(RUNS.iloc[pick], "t")


with tab_news:
    for _key in [k for k in st.session_state if str(k).startswith("news_")]:  # keep choices while another tab is open
        st.session_state[_key] = st.session_state[_key]
    if tab_news.open:  # fetch only when someone is looking
        show_club_news()


if jobs.active_count(JOBS):
    @st.fragment(run_every=3)
    def _watch_jobs():
        """While predictions run, check every 3 seconds and refresh the page when any of them changes state."""
        if jobs.states(jobs.snapshot()) != jobs.states(JOBS):
            st.rerun()
    _watch_jobs()


st.markdown(f'<div class="signoff">⚽ Football Prediction Agent · Designed &amp; built by '
            f'{_html.escape(CREATOR_NAME)} · {dt.date.today().year}</div>', unsafe_allow_html=True)
