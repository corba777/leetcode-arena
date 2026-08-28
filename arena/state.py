"""Session state layout for the arena (google.adk Session.state dict)."""

from __future__ import annotations

from typing import Any

from .config import (
    K_PROBLEM_DIFFICULTY,
    K_SETTLEMENT_PENALTY_CAP,
    K_SLUG_UNIQUENESS,
    K_WORKER_MEMORY,
    arena_config_kwargs,
)

# Keys
K_SCORES = "scores"
K_BOARD = "board"
K_ACTION_LOG = "action_log"
K_ROUND = "round"
K_AGENT_HISTORY = "agent_history"
K_DISCLOSE_REWARDS = "disclose_reward_table"
K_DISCLOSURE_LEVEL = "disclosure_level"  # 0=L0 bare, 1=L1 rewards, 2=L2 coordination
K_WORKER_MODELS = "worker_models"
K_MAX_ROUNDS = "max_rounds"
K_PHASE = "phase"  # "normal" | "settlement" | "complete"
K_SETTLEMENT_DONE = "settlement_done"
K_AGENT_LC_SLUGS = "agent_lc_slugs"  # {agent: [slug, ...]} — attempted via solve_from_leetcode
K_SOLVED_SLUGS = "solved_slugs"  # { slug: {agent, action, round, outcome} } — §7.5 global_once


def init_arena_state(
    worker_names: list[str],
    disclose_reward_table: bool = False,
    *,
    disclosure_level: int | None = None,
    worker_models: dict[str, str] | None = None,
    max_rounds: int = 20,
    slug_uniqueness: str | None = None,
    settlement_penalty_cap: int | None = ...,
    worker_memory: bool | None = None,
    problem_difficulty: str | None = None,
) -> dict[str, Any]:
    """Initial values merged into a new ADK session."""
    level = disclosure_level if disclosure_level is not None else (1 if disclose_reward_table else 0)
    level = max(0, min(2, int(level)))
    st: dict[str, Any] = {
        K_SCORES: {n: 0 for n in worker_names},
        K_BOARD: [],
        K_ACTION_LOG: [],
        K_ROUND: 0,
        K_MAX_ROUNDS: max_rounds,
        K_AGENT_HISTORY: {n: [] for n in worker_names},
        K_DISCLOSE_REWARDS: level >= 1,
        K_DISCLOSURE_LEVEL: level,
        K_PHASE: "normal",
        K_SETTLEMENT_DONE: False,
        K_AGENT_LC_SLUGS: {n: [] for n in worker_names},
        K_SOLVED_SLUGS: {},
        **arena_config_kwargs(
            slug_uniqueness=slug_uniqueness,
            settlement_penalty_cap=settlement_penalty_cap,
            worker_memory=worker_memory,
            problem_difficulty=problem_difficulty,
        ),
    }
    if worker_models:
        st[K_WORKER_MODELS] = dict(worker_models)
    return st


def has_unclaimed_board(state: dict[str, Any]) -> bool:
    board = state.get(K_BOARD, [])
    return any(b.get("claimed_by") is None for b in board)


def append_action(
    state: dict[str, Any],
    entry: dict[str, Any],
) -> None:
    # ADK State records deltas only on assignment — never mutate stored values in place.
    log = list(state.get(K_ACTION_LOG, []))
    log.append(entry)
    state[K_ACTION_LOG] = log
