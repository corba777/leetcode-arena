"""Arena tuning knobs from §7 (open questions) — env vars and CLI overrides."""

from __future__ import annotations

import os
from typing import Literal

SlugUniqueness = Literal["global_once", "unlimited"]
ProblemDifficulty = Literal["EASY", "MEDIUM", "HARD"]

K_SLUG_UNIQUENESS = "arena_slug_uniqueness"
K_SETTLEMENT_PENALTY_CAP = "settlement_penalty_cap"
K_WORKER_MEMORY = "worker_memory_enabled"
K_PROBLEM_DIFFICULTY = "problem_difficulty"


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    return str(raw).strip().lower() in ("1", "true", "yes", "on")


def resolve_slug_uniqueness(value: str | None = None) -> SlugUniqueness:
    raw = (value or os.getenv("ARENA_SLUG_UNIQUENESS", "global_once")).strip().lower()
    if raw in ("global_once", "once", "global"):
        return "global_once"
    if raw in ("unlimited", "repeat", "off", "false", "0"):
        return "unlimited"
    raise ValueError(
        f"Invalid slug uniqueness {raw!r}; use 'global_once' or 'unlimited' "
        "(ARENA_SLUG_UNIQUENESS)."
    )


def resolve_settlement_penalty_cap(value: int | None = ...) -> int | None:
    """None = uncapped cumulative −Σ; positive int = max sharer penalty magnitude per post."""
    if value is not ...:
        if value is None or value <= 0:
            return None
        return int(value)
    raw = os.getenv("ARENA_SETTLEMENT_PENALTY_CAP", "").strip()
    if not raw:
        return None
    cap = int(raw)
    return cap if cap > 0 else None


def resolve_worker_memory(value: bool | None = None) -> bool:
    if value is not None:
        return bool(value)
    return _env_bool("ARENA_WORKER_MEMORY", default=True)


def resolve_max_llm_calls(
    *,
    value: int | None = None,
    workers: int,
    rounds: int,
) -> int:
    """ADK RunConfig.max_llm_calls — total LLM calls for one arena invocation."""
    if value is not None:
        return int(value)
    raw = os.getenv("ARENA_MAX_LLM_CALLS", "").strip()
    if raw:
        return int(raw)
    # Tool loops (pick, get_problem, read_board, submit) can be several steps per worker.
    effective_rounds = max(1, int(rounds)) + 1  # +1 settlement when board posts remain
    return max(1000, int(workers) * effective_rounds * 15)


def resolve_problem_difficulty(value: str | None = None) -> str | None:
    """None = agents may pass difficulty per call; otherwise match-level fixed filter."""
    raw = (value or os.getenv("ARENA_PROBLEM_DIFFICULTY", "")).strip()
    if not raw:
        return None
    upper = raw.upper()
    if upper not in ("EASY", "MEDIUM", "HARD"):
        raise ValueError(
            f"Invalid problem difficulty {raw!r}; use EASY, MEDIUM, or HARD "
            "(--problem-difficulty or ARENA_PROBLEM_DIFFICULTY)."
        )
    return upper


def arena_config_kwargs(
    *,
    slug_uniqueness: str | None = None,
    settlement_penalty_cap: int | None = ...,
    worker_memory: bool | None = None,
    problem_difficulty: str | None = None,
) -> dict[str, object]:
    """Session-state fields for §7 knobs."""
    out: dict[str, object] = {
        K_SLUG_UNIQUENESS: resolve_slug_uniqueness(slug_uniqueness),
        K_SETTLEMENT_PENALTY_CAP: resolve_settlement_penalty_cap(settlement_penalty_cap),
        K_WORKER_MEMORY: resolve_worker_memory(worker_memory),
    }
    diff = resolve_problem_difficulty(problem_difficulty)
    if diff is not None:
        out[K_PROBLEM_DIFFICULTY] = diff
    return out
