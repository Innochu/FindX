"""
Background prediction jobs, so several matches can be predicted at the same time.

Each job runs predict.py in its own process (exactly as before) on a worker thread, so
the web page never waits for it. predict.py saves the finished prediction to the track
record itself; this module only tracks progress for the UI. The registry lives in this
module, so it survives Streamlit's page reruns and is shared by every browser tab.

At most MAX_PARALLEL run at once (each one makes paid Claude and Odds API calls, and the
APIs rate-limit); the rest wait their turn in the order they were started.
"""
import datetime as dt
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from team_names import display

ROOT = Path(__file__).parent
MAX_PARALLEL = max(1, int(os.getenv("MAX_PARALLEL_PREDICTIONS", "4")))
TIMEOUT_SECONDS = 900

_pool = ThreadPoolExecutor(max_workers=MAX_PARALLEL, thread_name_prefix="predict")
_lock = threading.Lock()
_jobs: dict = {}
ACTIVE = ("queued", "running")


def key(home: str, away: str, date: str) -> str:
    return f"{home}|{away}|{date}"


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def _work(k: str, cmd: list) -> None:
    with _lock:
        _jobs[k].update(state="running", started=_now())
    try:
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                              timeout=TIMEOUT_SECONDS)
        lines = [ln for ln in (proc.stdout or "").splitlines() if ln.startswith("{")]
        if not lines:
            raise RuntimeError((proc.stderr or proc.stdout or "no output").strip()[-1500:])
        data = json.loads(lines[-1])
        if "error" in data:
            raise RuntimeError(data["error"])
    except subprocess.TimeoutExpired:
        outcome = {"state": "failed", "error": f"Timed out after {TIMEOUT_SECONDS // 60} minutes."}
    except Exception as e:  # noqa: BLE001 - whatever went wrong becomes a message for the page
        outcome = {"state": "failed", "error": str(e)}
    else:
        outcome = {"state": "done", "notes": data.get("notes", []), "error": None}
    with _lock:
        _jobs[k].update(finished=_now(), **outcome)


def start(home: str, away: str, date: str, news: bool = True) -> bool:
    """Queue a prediction. Returns False (and does nothing) if this fixture is already queued or running."""
    k = key(home, away, date)
    cmd = [sys.executable, str(ROOT / "predict.py"), "--home", home, "--away", away,
           "--date", date, "--json"] + ([] if news else ["--no-news"])
    with _lock:
        if _jobs.get(k, {}).get("state") in ACTIVE:
            return False
        _jobs[k] = {"label": f"{display(home)} v {display(away)}", "state": "queued", "queued": _now(), "started": None,
                    "finished": None, "error": None, "notes": [], "news": news}
    _pool.submit(_work, k, cmd)
    return True


def snapshot() -> dict:
    """A copy of every job's current state, safe to read while workers keep updating."""
    with _lock:
        return {k: dict(v) for k, v in _jobs.items()}


def active_count(snap: dict = None) -> int:
    snap = snapshot() if snap is None else snap
    return sum(1 for j in snap.values() if j["state"] in ACTIVE)


def states(snap: dict) -> dict:
    return {k: j["state"] for k, j in snap.items()}
