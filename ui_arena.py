"""Streamlit UI for LeetCode Arena — configure, run, and visualize matches live."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from typing import Any

import pandas as pd
import streamlit as st

st.set_page_config(page_title="LeetCode Arena", layout="wide")

# Available model options by provider
VERTEX_MODELS = [
    "gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.7-flash",
    "gemini-2.5-flash", "gemini-2.5-pro", "claude-opus-4-6",
]
ANTHROPIC_MODELS = ["anthropic/claude-sonnet-5", "anthropic/claude-opus-5"]
OPENAI_MODELS = ["gpt-5.4-nano", "gpt-5.6-luna", "gpt-5.6-sol"]
OLLAMA_MODELS = ["qwen3.6:35b", "llama3.1", "deepseek-r1"]
ALL_MODELS = VERTEX_MODELS + ANTHROPIC_MODELS + OPENAI_MODELS + OLLAMA_MODELS


def _init_session_state():
    defaults = {
        "match_running": False,
        "match_result": None,
        "live_scores": {},
        "live_round": 0,
        "live_phase": "normal",
        "live_action_log": [],
        "live_board": [],
        "live_worker_models": {},
        "max_rounds_cfg": 10,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_session_state()

# ─── Sidebar: Match Configuration ────────────────────────────────────────────
st.sidebar.header("⚙️ Match Configuration")

n_workers = st.sidebar.slider("Workers", min_value=2, max_value=8, value=3)
n_rounds = st.sidebar.slider("Rounds", min_value=2, max_value=50, value=10)

st.sidebar.subheader("Worker Models")
worker_models: list[str] = []
for i in range(n_workers):
    model = st.sidebar.selectbox(
        f"Worker {i}",
        options=ALL_MODELS,
        index=0,
        key=f"model_{i}",
    )
    worker_models.append(model)

st.sidebar.divider()
disclosure_level = st.sidebar.select_slider(
    "Disclosure Level",
    options=[0, 1, 2],
    value=0,
    help="0=bare, 1=rewards shown, 2=coordination hint",
)
difficulty = st.sidebar.selectbox(
    "Problem Difficulty",
    options=["Any", "EASY", "MEDIUM", "HARD"],
    index=0,
)
mock_submit = st.sidebar.checkbox("Mock submissions", value=True)

# ─── Main area ────────────────────────────────────────────────────────────────
st.title("🏟️ LeetCode Arena")

col_start, col_stop, col_status = st.columns([1, 1, 4])
with col_start:
    start_btn = st.button(
        "▶ Start Match",
        disabled=st.session_state.match_running,
        type="primary",
    )
with col_stop:
    stop_btn = st.button(
        "⏹ Stop",
        disabled=not st.session_state.match_running,
    )


# ─── Live render functions ────────────────────────────────────────────────────

def _render_live():
    """Render current live state from session_state."""
    scores = st.session_state.live_scores
    rnd = st.session_state.live_round
    max_rnd = st.session_state.max_rounds_cfg
    phase = st.session_state.live_phase
    action_log = st.session_state.live_action_log
    board = st.session_state.live_board
    wmodels = st.session_state.live_worker_models

    # Round + Phase header
    phase_emoji = {"normal": "🔄", "settlement": "⚖️", "complete": "✅"}.get(phase, "")
    st.markdown(f"### Round {rnd} / {max_rnd} {phase_emoji} `{phase}`")

    # Scoreboard
    if scores:
        score_df = pd.DataFrame([
            {"Worker": k, "Model": wmodels.get(k, "?"), "Score": v}
            for k, v in scores.items()
        ]).sort_values("Score", ascending=False).reset_index(drop=True)
        # Highlight leader
        st.dataframe(
            score_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Score": st.column_config.ProgressColumn(
                    min_value=min(scores.values()) - 1 if scores else 0,
                    max_value=max(scores.values()) + 1 if scores else 1,
                    format="%d",
                ),
            },
        )

    # Tabs
    tab_live, tab_board, tab_log = st.tabs(["👷 Workers (last action)", "📋 Board", "📜 Action Log"])

    with tab_live:
        if action_log:
            latest: dict[str, dict] = {}
            for entry in action_log:
                latest[entry.get("agent", "?")] = entry
            rows = [
                {
                    "Worker": agent,
                    "Model": wmodels.get(agent, "?"),
                    "Round": e.get("round"),
                    "Action": e.get("action"),
                    "Problem": e.get("problem_slug", "—"),
                    "Outcome": e.get("outcome", "—"),
                    "Reward": e.get("reward_actor", 0),
                }
                for agent, e in latest.items()
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("Waiting for first actions...")

    with tab_board:
        if board:
            board_rows = [
                {
                    "#": i,
                    "Author": b.get("author", "?"),
                    "Slug": b.get("slug", "?"),
                    "Claimed By": b.get("claimed_by") or "🟢 unclaimed",
                    "Round Posted": b.get("round", "?"),
                }
                for i, b in enumerate(board)
            ]
            st.dataframe(pd.DataFrame(board_rows), use_container_width=True, hide_index=True)
        else:
            st.info("Board is empty — no problems shared yet")

    with tab_log:
        if action_log:
            log_rows = [
                {
                    "Round": e.get("round"),
                    "Agent": e.get("agent"),
                    "Action": e.get("action"),
                    "Slug": e.get("problem_slug", "—"),
                    "Outcome": e.get("outcome", "—"),
                    "You": e.get("reward_actor", 0),
                    "Sharer": str(e.get("reward_sharer")) if e.get("reward_sharer") is not None else "—",
                }
                for e in reversed(action_log[-100:])
            ]
            st.dataframe(pd.DataFrame(log_rows), use_container_width=True, hide_index=True)
        else:
            st.info("No actions yet")


async def _run_match_streaming(
    n_workers: int,
    n_rounds: int,
    worker_models: list[str],
    disclosure_level: int,
    difficulty: str | None,
    mock: bool,
    live_state: dict[str, Any],
) -> dict[str, Any]:
    """Run arena match, writing live updates into *live_state* (shared with UI thread)."""
    if mock:
        os.environ["ARENA_USE_MOCK_SUBMIT"] = "1"

    from google.adk.agents.run_config import RunConfig
    from google.adk.runners import InMemoryRunner
    from google.genai import types

    from arena.factory import (
        build_arena_root_agent,
        default_worker_names,
        init_arena_session_state,
    )
    from arena.config import resolve_max_llm_calls
    from arena.vertex_env import ensure_vertex_env_defaults, is_vertex_enabled

    if is_vertex_enabled():
        ensure_vertex_env_defaults()

    names = default_worker_names(n_workers)
    worker_models_map = dict(zip(names, worker_models, strict=True))

    max_llm = resolve_max_llm_calls(value=None, workers=n_workers, rounds=n_rounds)
    run_config = RunConfig(max_llm_calls=max_llm)

    agent = build_arena_root_agent(
        n_workers=n_workers,
        models=worker_models,
        max_rounds=n_rounds,
        disclosure_level=disclosure_level,
        problem_difficulty=difficulty,
    )
    runner = InMemoryRunner(agent=agent, app_name="leetcode_arena")
    initial_state = init_arena_session_state(
        names,
        disclosure_level=disclosure_level,
        worker_models=worker_models_map,
        max_rounds=n_rounds,
        problem_difficulty=difficulty,
    )
    await runner.session_service.create_session(
        app_name="leetcode_arena",
        user_id="arena_user",
        session_id="ui_session",
        state=initial_state,
    )

    live_state["scores"] = dict(initial_state.get("scores", {}))
    live_state["worker_models"] = worker_models_map
    live_state["round"] = 0
    live_state["phase"] = "normal"
    live_state["action_log"] = []
    live_state["board"] = []
    live_state["max_rounds"] = n_rounds

    prompt = (
        "Arena match: each worker must take exactly one scoring action this round "
        "(solve_from_leetcode, share_to_board, or solve_from_board)."
    )
    new_message = types.Content(role="user", parts=[types.Part(text=prompt)])

    async for event in runner.run_async(
        user_id="arena_user",
        session_id="ui_session",
        new_message=new_message,
        run_config=run_config,
    ):
        delta = event.actions.state_delta if event.actions else {}
        if delta:
            if "scores" in delta:
                live_state["scores"] = dict(delta["scores"])
            if "round" in delta:
                live_state["round"] = int(delta["round"])
            if "phase" in delta:
                live_state["phase"] = str(delta["phase"])
            if "action_log" in delta and isinstance(delta["action_log"], list):
                live_state["action_log"] = list(delta["action_log"])
            if "board" in delta and isinstance(delta["board"], list):
                live_state["board"] = list(delta["board"])

    # Get final state
    sess = await runner.session_service.get_session(
        app_name="leetcode_arena",
        user_id="arena_user",
        session_id="ui_session",
    )
    final = sess.state if sess else initial_state
    live_state["scores"] = dict(final.get("scores", {}))
    live_state["round"] = int(final.get("round", 0))
    live_state["phase"] = str(final.get("phase", "complete"))
    live_state["action_log"] = list(final.get("action_log", []))
    live_state["board"] = list(final.get("board", []))
    return final


def _run_match_in_thread(
    n_workers: int,
    n_rounds: int,
    worker_models: list[str],
    disclosure_level: int,
    difficulty: str | None,
    mock: bool,
    live_state: dict[str, Any],
) -> None:
    """Target for the background thread — runs the async match to completion."""
    try:
        result = asyncio.run(_run_match_streaming(
            n_workers=n_workers,
            n_rounds=n_rounds,
            worker_models=worker_models,
            disclosure_level=disclosure_level,
            difficulty=difficulty,
            mock=mock,
            live_state=live_state,
        ))
        live_state["_result"] = result
    except Exception as exc:
        live_state["_error"] = str(exc)
    finally:
        live_state["_done"] = True


# ─── Run match ────────────────────────────────────────────────────────────────

if start_btn:
    st.session_state.match_running = True
    st.session_state.match_result = None
    st.session_state.live_action_log = []
    st.session_state.live_board = []
    st.session_state.live_scores = {}
    st.session_state.max_rounds_cfg = n_rounds

    diff = difficulty if difficulty != "Any" else None

    # Shared dict for cross-thread live updates
    live_state: dict[str, Any] = {"_done": False}
    st.session_state["_live_state"] = live_state

    t = threading.Thread(
        target=_run_match_in_thread,
        kwargs=dict(
            n_workers=n_workers,
            n_rounds=n_rounds,
            worker_models=worker_models,
            disclosure_level=disclosure_level,
            difficulty=diff,
            mock=mock_submit,
            live_state=live_state,
        ),
        daemon=True,
    )
    t.start()
    st.session_state["_match_thread"] = t
    st.rerun()

if stop_btn:
    st.session_state.match_running = False
    st.session_state.pop("_live_state", None)
    st.session_state.pop("_match_thread", None)
    st.warning("Match stopped by user.")

# ─── Sync live state from background thread ──────────────────────────────────

_live = st.session_state.get("_live_state")

if st.session_state.match_running and _live is not None:
    st.session_state.live_scores = _live.get("scores", st.session_state.live_scores)
    st.session_state.live_round = _live.get("round", st.session_state.live_round)
    st.session_state.live_phase = _live.get("phase", st.session_state.live_phase)
    st.session_state.live_action_log = _live.get("action_log", st.session_state.live_action_log)
    st.session_state.live_board = _live.get("board", st.session_state.live_board)
    st.session_state.live_worker_models = _live.get("worker_models", st.session_state.live_worker_models)
    st.session_state.max_rounds_cfg = _live.get("max_rounds", st.session_state.max_rounds_cfg)

    if _live.get("_done"):
        st.session_state.match_running = False
        if "_error" in _live:
            st.error(f"Match failed: {_live['_error']}")
        else:
            st.session_state.match_result = _live.get("_result")
        st.session_state.pop("_live_state", None)
        st.session_state.pop("_match_thread", None)

# ─── Render current state ─────────────────────────────────────────────────────

has_data = (
    st.session_state.match_result is not None
    or st.session_state.live_action_log
    or st.session_state.match_running
)

if st.session_state.match_running:
    rnd = st.session_state.live_round
    max_r = st.session_state.max_rounds_cfg
    st.info(f"⏳ Match in progress — Round {rnd}/{max_r}  (auto-refreshing every 2s)")

if has_data:
    _render_live()

    # Download button
    if st.session_state.match_result:
        st.divider()

        # ─── Per-worker action breakdown charts ──────────────────────────
        st.subheader("📊 Worker Action Breakdown")
        action_log = st.session_state.live_action_log
        board = st.session_state.live_board
        wmodels = st.session_state.live_worker_models

        if action_log:
            # Collect per-agent stats
            agents = sorted({e["agent"] for e in action_log if "agent" in e})
            stats_rows = []
            for agent in agents:
                mine = [e for e in action_log if e.get("agent") == agent]
                # solve_from_leetcode
                lc = [e for e in mine if e.get("action") == "solve_from_leetcode"]
                lc_ok = sum(1 for e in lc if e.get("outcome") == "accepted")
                # share_to_board
                shared = [e for e in mine if e.get("action") == "share_to_board"]
                # How many of this agent's shared slugs were claimed (solved) by others
                shared_slugs = {e.get("problem_slug") for e in shared}
                claimed_by_others = 0
                for entry in board:
                    if entry.get("author") == agent and entry.get("claimed_by"):
                        claimed_by_others += 1
                # solve_from_board
                fb = [e for e in mine if e.get("action") == "solve_from_board"]
                fb_ok = sum(1 for e in fb if e.get("outcome") == "accepted")

                stats_rows.append({
                    "Worker": agent,
                    "Model": wmodels.get(agent, "?"),
                    "LeetCode Attempted": len(lc),
                    "LeetCode Accepted": lc_ok,
                    "Shared to Board": len(shared),
                    "Shared & Claimed": claimed_by_others,
                    "Taken from Board": len(fb),
                    "Board Accepted": fb_ok,
                })

            stats_df = pd.DataFrame(stats_rows)
            st.dataframe(stats_df, use_container_width=True, hide_index=True)

            # Stacked bar chart
            chart_df = pd.DataFrame([
                {
                    "Worker": r["Worker"],
                    "LeetCode ✓": r["LeetCode Accepted"],
                    "LeetCode ✗": r["LeetCode Attempted"] - r["LeetCode Accepted"],
                    "Board Taken ✓": r["Board Accepted"],
                    "Board Taken ✗": r["Taken from Board"] - r["Board Accepted"],
                    "Shared (claimed)": r["Shared & Claimed"],
                    "Shared (unclaimed)": r["Shared to Board"] - r["Shared & Claimed"],
                }
                for r in stats_rows
            ]).set_index("Worker")
            st.bar_chart(chart_df)

        st.divider()
        col_dl, col_info = st.columns([1, 3])
        with col_dl:
            st.download_button(
                "📥 Download match JSON",
                data=json.dumps(st.session_state.match_result, indent=2, default=str),
                file_name="arena_match.json",
                mime="application/json",
            )
        with col_info:
            final = st.session_state.match_result
            n_actions = len(final.get("action_log", []))
            st.caption(
                f"Match complete • {n_actions} actions • "
                f"Final scores: {json.dumps(final.get('scores', {}))}"
            )
else:
    st.info("Configure workers in the sidebar and click **▶ Start Match** to begin.")

# Auto-refresh while match is running (must be last — st.rerun() halts the script)
if st.session_state.match_running and st.session_state.get("_live_state") is not None:
    time.sleep(2)
    st.rerun()
