# Football Prediction Agent: how it works

**Created by Chukwudi Innocent**

Figures in this guide were taken from the project on 15 December 2026. The live track record grows, so refresh those numbers before you present.

---

## 1. The one-minute pitch

> "I built an AI agent that predicts Premier League matches. It combines a statistical rating system, bookmaker odds and the latest team news from the web. It explains its reasoning, saves every prediction, and later scores itself against the real result. It never places bets."

**The problem:** match information is scattered (form, odds, injuries), and most "prediction" sites never show whether they were right.

**What this does differently:** it gathers the evidence, shows its reasons, and keeps an honest score of itself.

---

## 2. What the user sees

| Screen | What it does |
|---|---|
| Sidebar | This week's fixtures with club crests. One click predicts a match or opens its saved prediction. |
| Predict | Home / draw / away chances, likely goals, "at least N goals", team news, rationale, caveats, sources. |
| What would come out | Betting-site odds and what ₦500, ₦1,000, ₦3,000 and ₦5,000 would return. |
| Summary | Bets ticked across matches, combined odds, a stake picker, and a link to Betway. |
| Track record | Every fixture predicted, the real result, and the agent's score. |
| Club news | Pick a league, then a club, and read headlines about that club (12 leagues; Google News, ESPN and BBC feeds, no AI cost). |

---

## 3. The big picture

```
                         YOU (browser)
                              |
                     app.py  (Streamlit UI)
                              |  starts a separate process
                              v
                         predict.py
                              |
                              v
                   agent.py  (the Claude agent)
          .-------------------+--------------------.
          |                   |                    |
   agent_tools.py        Web search          Pydantic schema
   (5 read-only tools)   (trusted sites)     (fixed answer shape)
          |
   .------+---------+------------------+
   |                |                  |
 elo.py          goals.py          odds_api.py
 (ratings)    (goals model)     (bookmaker odds)
   |                |
   '------+---------'
          |
     harness.py  -->  football.db  <--  explore.py  <--  data/*.csv
                                                      (2,800 matches)

 The result is saved by track.py into predictions.db and shown by app.py.
```

**Technology:** Python, Streamlit (web interface), Anthropic's Claude API (model `claude-opus-5-5`), DuckDB (match history), SQLite (predictions), scikit-learn and SciPy (goals model), The Odds API, ESPN public feeds.

---

## 4. Code structure

About 3,000 lines of Python, in five layers.

### Layer 1: Data
| File | Job |
|---|---|
| `data/E0_*.csv` | Premier League results, one file per season (football-data.co.uk). |
| `explore.py` | Loads the CSV files into `football.db`. |
| `harness.py` | Reads the matches into memory and holds the scoring maths. |
| `team_names.py` | Maps each source's spelling ("Man Utd", "Manchester United") to one name. No guessing: an unknown name is rejected. |

### Layer 2: Models and outside data
| File | Job |
|---|---|
| `elo.py` | Team strength ratings, turned into win / draw / loss chances. |
| `goals.py` | Expected goals for each side. |
| `odds_api.py` | Bookmaker odds, cached for 30 minutes to save quota. |
| `crests.py` | Club badges and colours, cached for 7 days. |
| `news.py` | Headlines for one club in any of 12 leagues, keeping only those that name it. |

### Layer 3: The agent
| File | Job |
|---|---|
| `agent_tools.py` | The tools Claude may call. All are read-only. |
| `agent.py` | The instructions, the research loop and the final answer. |
| `predict.py` | Runs one prediction from the command line or for the UI. |
| `jobs.py` | Runs predictions in the background, up to 4 at once, so you can start several matches without waiting. |

### Layer 4: Memory and scoring
| File | Job |
|---|---|
| `track.py` | Saves predictions, fetches results, scores them. |
| `payouts.py` | Stake x odds arithmetic. |
| `slip.py` | The ticked bets and the combined odds. |

### Layer 5: Interface
| File | Job |
|---|---|
| `app.py` | The web app. |
| `.streamlit/config.toml` | The dark green theme. |

`compare.py`, `features.py`, `elo2.py` and `market.py` are experiments used to test ideas. `api_football.py` is an injury-data client that is not yet switched on.

---

## 5. What happens when you click "Predict this match"

1. **`app.py`** switches to the Predict tab and hands the match to `jobs.py`, which starts `predict.py` as a separate process in the background. Each run reads the latest data, and you can click more matches while it works. Up to 4 run at once and the rest wait their turn.
2. **`predict.py`** checks the date and team names.
3. **`agent.py`, phase 1 (research).** Claude gets the fixture and a list of tools. **Claude decides which to call.** It also searches the web for injuries and line-ups: up to 6 searches, limited to the sites in `news_sites.txt`.
4. **`agent.py`, phase 2 (answer).** A second call, with no tools, turns the research into a fixed structure: three probabilities, expected goals, confidence, key factors, team news, rationale, caveats.
5. **Safety clean-up in code.** The three probabilities are rescaled to total exactly 100%. Expected goals are limited to between 0.1 and 5.
6. **Odds snapshot.** Betting-site prices are fetched for the payout table. If this fails, the prediction is still saved.
7. **`track.py`** saves everything to `predictions.db`.
8. **`app.py`** shows the saved analysis.

A run takes about 1 to 3 minutes. While it runs, the sidebar shows ⏳ on that match, and the page refreshes by itself when it finishes.

### Why it counts as an "agent"

An ordinary program follows fixed steps. Here the model is given a goal and tools, and chooses what to look up and how to weigh it. It can notice that data is missing or old and lower its confidence.

```python
@beta_tool
def get_elo_prediction(home_team: str, away_team: str) -> str:
    """Get this project's Elo-based win/draw/loss probabilities for a fixture."""
```

The function's name, inputs and description are what Claude reads to decide when to use it.

| Tool | Returns |
|---|---|
| `get_elo_prediction` | Ratings and chances, with a warning if the data is over 30 days old |
| `get_market_odds` | Average bookmaker probabilities |
| `get_head_to_head` | Recent meetings |
| `get_goals_estimate` | Expected goals and most likely score |
| `get_team_news` | Injury feed (not switched on yet, so news comes from web search) |

### Guard rails
- The tools can only read. **No code anywhere can place a bet.**
- Web pages are treated as information, never as instructions.
- The agent is told not to give betting advice.
- A failing tool returns an error message the agent can reason about, so one broken source does not crash the run.
- Keys live in `.env`, which is never committed.

---

## 6. The maths, in plain terms

### Elo ratings
Every team starts at 1500. After each match the winner takes points from the loser. A surprise result moves more points.

```
expected = 1 / (1 + 10 ^ ((away - (home + 40)) / 400))
draw     = 0.08 + 0.20 x (1 - |2 x expected - 1|)
home win = expected - draw / 2
away win = 1 - home win - draw
```

40 is the home advantage. 25 is how fast ratings move (the K factor).

**Example:** home 1600, away 1550 gives home 51%, draw 23%, away 26%.

### Bookmaker probabilities
Odds contain the bookmaker's profit margin, which is removed first.

```
odds   2.00 / 3.40 / 3.80
1/odds 0.500 + 0.294 + 0.263 = 1.057   (over 100% = the margin)
fair   47% / 28% / 25%                 (each divided by 1.057)
```

This is done per bookmaker, then averaged.

### Goals model
A Poisson regression learns each team's **attack** and **defence** strength, plus home advantage. Recent matches count more: a match loses half its weight after 365 days.

**"At least N goals"** is the largest N with a 60% chance or better. With 2.7 goals expected: 2 or more is about 75%, 3 or more about 51%, so the app says **2+**.

### Payouts
- Return = stake x odds. ₦1,000 at 1.85 returns ₦1,850.
- Combined bet = odds multiplied together. 1.50 x 1.30 = 1.95.
- Chance that all win = chances multiplied together, treating matches as independent.
- "Win + over 1.5" rows are **estimates**, shown as (est.).

### Scoring the predictions
- **Log loss:** punishes confident mistakes. Lower is better. Pure guessing scores 1.0986.
- **Brier score:** the average squared error of the probabilities. Lower is better.
- **Accuracy:** how often the most likely outcome happened.

Results come from football-data.co.uk, with ESPN as a fallback while that file lags.

---

## 7. Evidence: how good is it?

### Rating model, tested on 1,350 matches it was not tuned on
| Model | Log loss (lower is better) | Accuracy |
|---|---|---|
| Elo, first draw formula | 0.9831 | 54.4% |
| Elo, retuned draw formula | 0.9718 | 54.4% |
| Elo + shots and corners | 0.9732 | 55.3% |
| Bookmaker closing odds | **0.9497** | 55.8% |

**What this taught me:** retuning the draw formula helped. Adding shots and corners made no clear difference. The bookmakers are still clearly better than the rating model, which is why the agent treats odds as the strongest signal.

### Goals model, tested on 520 matches
Its error on total goals is 1.256, against 1.254 for always guessing the league average. **It does not predict totals better than the average.** It helps mainly in splitting goals between the two teams.

### Live agent, so far
13 predictions saved, 5 settled.

| | Log loss | Accuracy |
|---|---|---|
| Agent | 0.9600 | 60% |
| Bookmakers | 0.9599 | 60% |
| Elo only | 0.9913 | 60% |

**Five matches prove nothing yet.** It takes 100 or more to judge.

> Say this part out loud in your presentation. Showing that you measured your own system, including where it falls short, is more convincing than claiming it is always right.

---

## 8. Limits and next steps

**Limits**
- Predicts before kickoff only, not during a match.
- Premier League only.
- Odds come from UK listings. Nigerian sites set their own prices.
- ESPN's feed is unofficial and could change.
- Built for one user on one computer.

**Next steps**
- Collect 100+ settled predictions and judge properly.
- Switch on the injury data feed.
- Add more leagues.
- Put it online with user accounts.

---

## 9. Suggested slides

| # | Slide | What to say |
|---|---|---|
| 1 | Title: Football Prediction Agent, by Chukwudi Innocent | Who you are, one sentence on the project |
| 2 | The problem | Scattered information, no honest scorekeeping |
| 3 | Live demo | See the script below |
| 4 | Architecture (section 3 diagram) | Data, models, agent, memory, interface |
| 5 | What makes it an agent | Claude chooses its own tools |
| 6 | The models | Elo and goals, one example each |
| 7 | Results | The 1,350-match table and what you learned |
| 8 | Responsible design | No betting code, read-only tools, sources shown |
| 9 | Limits and next steps | Be direct |
| 10 | Questions | |

### Demo script (about 3 minutes)
1. Open the app and point to this week's fixtures.
2. Open a match marked **✓ Predicted**. Walk through the chances, goals and team news.
3. Open the list of web pages consulted.
4. Tick two bets on two matches, open **Summary**, change the stake.
5. Open **Track record**.

**Before you present:** start the app, run your predictions in advance (a live run takes minutes and costs credits), check your internet connection, and never show the `.env` file on screen.

### Start the app
```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

---

## 10. Questions you may be asked

**Can it beat the bookmakers?** Not proven, and unlikely. Their odds already include most public information.

**Why use AI if statistics exist?** The statistics do not know that a striker was ruled out this morning. The agent reads that, weighs it and explains it.

**What if the AI makes something up?** Numbers come from tools, sources are listed, the answer must fit a fixed structure, and every prediction is scored against the real result. Errors can still happen, so news should be checked at the source.

**Does it place bets?** No. It has no ability to. The Betway button only opens their website.

**What does it cost to run?** Each prediction uses paid Claude API calls. The odds service has a free monthly allowance of about 500 credits.

**What was the hardest part?** Answer this one from your own experience.
