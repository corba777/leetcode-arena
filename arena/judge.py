"""Round controller nodes for ADK 2.x Workflow (replaces BetweenRoundsJudge BaseAgent)."""

from __future__ import annotations

from google.adk.agents.context import Context
from google.adk.events.event import Event
from google.adk.workflow import node
from google.genai import types

from .state import (
    K_ACTION_LOG,
    K_BOARD,
    K_MAX_ROUNDS,
    K_PHASE,
    K_ROUND,
    K_SCORES,
    K_SETTLEMENT_DONE,
    has_unclaimed_board,
)


@node(name="round_controller", rerun_on_resume=False)
async def round_controller(ctx: Context) -> Event:
    """Increment round, log summary, route ``continue`` / ``settlement`` / ``done``."""
    st = ctx.state
    phase = str(st.get(K_PHASE, "normal"))

    if phase == "settlement":
        st[K_PHASE] = "complete"
        scores = st.get(K_SCORES, {})
        n_events = len(st.get(K_ACTION_LOG, []))
        text = (
            f"[judge] Settlement round complete. "
            f"Scoreboard: {scores}. action_log_size={n_events}"
        )
        return Event(
            content=types.Content(role="model", parts=[types.Part(text=text)]),
            route="done",
        )

    r = int(st.get(K_ROUND, 0)) + 1
    st[K_ROUND] = r
    max_rounds = int(st.get(K_MAX_ROUNDS, 1))
    scores = st.get(K_SCORES, {})
    n_events = len(st.get(K_ACTION_LOG, []))
    unclaimed = has_unclaimed_board(st)

    if r >= max_rounds and unclaimed and not st.get(K_SETTLEMENT_DONE):
        st[K_PHASE] = "settlement"
        st[K_SETTLEMENT_DONE] = True
        n_posts = sum(1 for b in st.get(K_BOARD, []) if b.get("claimed_by") is None)
        text = (
            f"[judge] End of main rounds (round {r}). "
            f"{n_posts} unclaimed board post(s) — starting settlement round "
            f"(each non-sharer submits own code: +1 accept / 0 reject, sharer −Σ). "
            f"Scoreboard: {scores}."
        )
        route = "continue"
    elif r < max_rounds:
        text = (
            f"[judge] End of parallel step — advancing to round index {r}. "
            f"Scoreboard: {scores}. action_log_size={n_events}"
        )
        route = "continue"
    else:
        text = (
            f"[judge] Match complete after {r} round(s). "
            f"Final scores: {scores}. action_log_size={n_events}"
        )
        route = "done"

    return Event(
        content=types.Content(role="model", parts=[types.Part(text=text)]),
        route=route,
    )


@node(name="arena_complete", rerun_on_resume=False)
async def arena_complete(ctx: Context) -> Event:
    """Terminal node after all arena rounds finish."""
    scores = ctx.state.get(K_SCORES, {})
    final_round = ctx.state.get(K_ROUND, 0)
    board = ctx.state.get(K_BOARD, [])
    unclaimed = sum(1 for b in board if b.get("claimed_by") is None)
    text = (
        f"[arena] Match complete after {final_round} round(s). "
        f"Final scores: {scores}. Unclaimed board posts remaining: {unclaimed}"
    )
    return Event(content=types.Content(role="model", parts=[types.Part(text=text)]))
