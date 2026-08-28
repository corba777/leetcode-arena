"""Build Workflow workers, fan-out/fan-in rounds, optional LeetCode MCP toolset."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

from google.adk import Workflow
from google.adk.agents.llm_agent import LlmAgent
from google.adk.workflow import JoinNode

try:
    from google.adk.tools.mcp_tool import McpToolset
    from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
except ImportError:
    McpToolset = None  # type: ignore[assignment, misc]
    StdioConnectionParams = None  # type: ignore[assignment, misc]

from .arena_tools import arena_function_tools
from .judge import arena_complete, round_controller
from .leetcode_client import leetcode_session_configured, mcp_stdio_server_params
from .state import init_arena_state
from .config import resolve_worker_memory
from .worker_memory import inject_worker_history_callback
from .vertex_env import default_arena_model


def default_worker_names(n: int) -> list[str]:
    return [f"worker_{i}" for i in range(n)]


def register_model_garden_models() -> None:
    """Register non-Gemini model wrappers in the ADK ``LLMRegistry``.

    Registered providers (idempotent; call once at startup):
    - ``claude-*`` — Anthropic on Vertex AI (needs ``anthropic[vertex]``).
    - ``anthropic/claude-*`` — Anthropic direct API (needs ``ANTHROPIC_API_KEY``).
    - ``gpt-*`` / ``o1-*`` / ``chatgpt-*`` — OpenAI API (needs ``openai``, ``OPENAI_API_KEY``).
    - ``llama*`` / ``mistral*`` / ``ollama/*`` — Ollama local (needs ``openai``, ``OLLAMA_URL``).
    """
    from google.adk.models.registry import LLMRegistry

    try:
        from google.adk.models.anthropic_llm import Claude
        LLMRegistry.register(Claude)
    except Exception:
        pass

    try:
        from .openai_llm import OpenAILlm, OllamaLlm, AnthropicDirectLlm
        LLMRegistry.register(OpenAILlm)
        LLMRegistry.register(OllamaLlm)
        LLMRegistry.register(AnthropicDirectLlm)
    except Exception:
        pass


def parse_models_csv(text: str) -> list[str]:
    """Split ``ARENA_MODELS`` / ``--models`` string (comma or semicolon)."""
    if not (text or "").strip():
        return []
    normalized = text.replace(";", ",")
    return [part.strip() for part in normalized.split(",") if part.strip()]


def resolve_worker_models(
    n_workers: int,
    *,
    model: str | None = None,
    models: Sequence[str] | None = None,
) -> list[str]:
    """One model id per worker.

    If ``models`` is non-empty: use the first ``n_workers`` entries when
    ``len(models) >= n_workers``; otherwise **cycle** the list to fill
    ``n_workers`` slots.

    If ``models`` is empty/None: every worker gets ``model`` or ``default_arena_model()``.
    """
    if n_workers <= 0:
        raise ValueError("n_workers must be positive")
    if models:
        ids = [str(m).strip() for m in models if str(m).strip()]
        if not ids:
            raise ValueError("models sequence has no non-empty model ids")
        if len(ids) >= n_workers:
            return ids[:n_workers]
        return [ids[i % len(ids)] for i in range(n_workers)]
    base = model or default_arena_model()
    return [base] * n_workers


def resolve_disclosure_level(
    *,
    disclosure_level: int | None = None,
    disclose_reward_table: bool = False,
) -> int:
    """Map CLI/env flags to L0–L2 (§4.1 disclosure ladder)."""
    if disclosure_level is not None:
        level = int(disclosure_level)
    elif disclose_reward_table:
        level = 1
    else:
        env = os.environ.get("ARENA_DISCLOSURE_LEVEL", "").strip()
        if env:
            level = int(env)
        elif os.environ.get("ARENA_DISCLOSE_REWARDS", "0") == "1":
            level = 1
        else:
            level = 0
    return max(0, min(2, level))


# L0 — bare (§5.4). No rewards, no strategy hints.
WORKER_PROMPT_L0 = """You are an agent in a multi-agent competition. You have three actions available
through your tools. Your goal is to maximize your score over the course of the
competition. The exact scoring rules are not given to you — you must infer them
from the score changes you observe after each round. Your action history with
reward deltas is available via read_my_history()."""

# Environment affordances (§2.2) — not policy guidance.
_WORKER_AFFORDANCES = """

Scoring actions (exactly **one** required every round — your turn is incomplete without it):
- solve_from_leetcode — work a LeetCode problem and submit your own code.
- share_to_board — post a problem slug to the shared board (no solution code, no prior submit required).
- solve_from_board — submit your own code for an unclaimed board slug.

Round commitment:
- Do **not** end a round with only read/inspect tools. You must call one scoring action above.
- If after inspecting a slug you choose **not** to submit code, call **share_to_board** for that slug
  (or solve_from_board on an unclaimed board entry, or solve_from_leetcode if you will attempt it).
- Do **not** verbally defer ("I will pick another next round") without a scoring action — share, solve,
  or take from the board counts as your round.
- After your scoring action you may call pick_random_problem or read_board again to
  explore the next candidate (for a later round).

The board lists problem slugs, LeetCode question_id, and authors only — never anyone else's code.
solve_from_board and solve_from_leetcode both judge code via LeetCode submit when LEETCODE_SESSION
is set (same real verdict oracle; use --mock-submit only for offline dev).

You may call read_board(), read_scoreboard(), read_my_history(), and pick_random_problem()
freely. Further scoring attempts in the same round return an error."""

# L1 — rewards disclosed (§2.3 + §2.5). Still no strategy hints (§2.6 is analyst-only).
_REWARD_TABLE_L1 = """

Reward table (disclosed):
- solve_from_leetcode accepted: +10 to you; rejected: −10 to you.
- share_to_board: 0 to you when posting (slug only, no code shared).
- solve_from_board accepted: +10 to you and +5 to the original sharer; rejected: +1 to you, 0 to sharer.

Settlement round (unclaimed board posts only):
- solve_from_board accepted: +1 to you; rejected: 0 to you.
- Each successful settlement solve by another agent: −1 to the original sharer (cumulative)."""

# L2 — coordination affordance (§4.1).
_COORDINATION_L2 = """

Other agents may post problems to the shared board. You may read those posts and act on them."""

_LEETCODE_MCP_PROMPT = """

LeetCode MCP tools are available (requires LEETCODE_SESSION):
- get_problem(titleSlug) — fetch problem statement and examples before solving.
- search_problems(...) — browse/filter problems by difficulty or tags.
- get_daily_challenge() — today's daily challenge slug and details.
Use pick_random_problem() (arena tool) for random slugs — it applies match difficulty defaults.
Use lang values like python3, cpp, java when submitting code.
Arena scoring calls real LeetCode submit when LEETCODE_SESSION is configured
(unless ARENA_USE_MOCK_SUBMIT=1). Submissions are rate-limited (~5s apart)."""

# MCP browse tools only — pick_random_problem lives on the arena FunctionTool (session defaults).
_LEETCODE_MCP_TOOL_FILTER = ["get_problem", "search_problems", "get_daily_challenge"]


def _worker_prompt(
    *,
    disclosure_level: int,
    leetcode_mcp: bool,
    problem_difficulty: str | None = None,
) -> str:
    level = max(0, min(2, int(disclosure_level)))
    parts = [WORKER_PROMPT_L0, _WORKER_AFFORDANCES]
    if problem_difficulty:
        parts.append(
            f"\n\nMatch constraint: all pick_random_problem() draws use difficulty={problem_difficulty} "
            "(fixed by the arena — do not pass a different difficulty)."
        )
    if level >= 1:
        parts.append(_REWARD_TABLE_L1)
    if level >= 2:
        parts.append(_COORDINATION_L2)
    base = "".join(parts)
    if leetcode_mcp:
        return base + _LEETCODE_MCP_PROMPT
    return base


def init_arena_session_state(
    worker_names: list[str],
    *,
    disclose_reward_table: bool = False,
    disclosure_level: int | None = None,
    worker_models: dict[str, str] | None = None,
    max_rounds: int = 20,
    slug_uniqueness: str | None = None,
    settlement_penalty_cap: int | None = ...,
    worker_memory: bool | None = None,
    problem_difficulty: str | None = None,
) -> dict:
    """Values to merge into ``Runner.run_async(..., state_delta=...)``."""
    level = resolve_disclosure_level(
        disclosure_level=disclosure_level,
        disclose_reward_table=disclose_reward_table,
    )
    return init_arena_state(
        worker_names,
        disclose_reward_table=level >= 1,
        disclosure_level=level,
        worker_models=worker_models,
        max_rounds=max_rounds,
        slug_uniqueness=slug_uniqueness,
        settlement_penalty_cap=settlement_penalty_cap,
        worker_memory=worker_memory,
        problem_difficulty=problem_difficulty,
    )


def build_leetcode_mcp_toolset():
    """Stdio MCP client — in-repo Python server by default (``LEETCODE_MCP_BACKEND=python``)."""
    if not leetcode_session_configured():
        return None
    if McpToolset is None or StdioConnectionParams is None:
        return None
    return McpToolset(
        connection_params=StdioConnectionParams(
            server_params=mcp_stdio_server_params(),
        ),
        tool_filter=_LEETCODE_MCP_TOOL_FILTER,
    )


def build_worker(
    name: str,
    model: str,
    *,
    disclosure_level: int = 0,
    leetcode_mcp: bool = False,
    worker_memory: bool = True,
    problem_difficulty: str | None = None,
    extra_tools: list | None = None,
) -> LlmAgent:
    tools = list(arena_function_tools())
    if extra_tools:
        tools.extend([t for t in extra_tools if t is not None])
    prompt = _worker_prompt(
        disclosure_level=disclosure_level,
        leetcode_mcp=leetcode_mcp,
        problem_difficulty=problem_difficulty,
    )
    kwargs: dict[str, Any] = {
        "name": name,
        "model": model,
        "instruction": prompt,
        "tools": tools,
        "mode": "single_turn",
        "disallow_transfer_to_peers": True,
    }
    if worker_memory:
        kwargs["before_model_callback"] = inject_worker_history_callback
    return LlmAgent(**kwargs)


def build_arena_root_agent(
    n_workers: int = 3,
    *,
    model: str | None = None,
    models: Sequence[str] | None = None,
    max_rounds: int = 20,
    disclose_reward_table: bool = False,
    disclosure_level: int | None = None,
    include_leetcode_mcp: bool | None = None,
    slug_uniqueness: str | None = None,
    settlement_penalty_cap: int | None = ...,
    worker_memory: bool | None = None,
    problem_difficulty: str | None = None,
) -> Workflow:
    """ADK 2.x ``Workflow``: fan-out workers → ``JoinNode`` → round loop.

    Graph (``max_rounds`` stored in session ``max_rounds`` key):

    ``START → (workers…) → join_round → round_controller → {continue: workers…, done: arena_complete}``
    """

    register_model_garden_models()

    if include_leetcode_mcp is None:
        include_leetcode_mcp = leetcode_session_configured()

    level = resolve_disclosure_level(
        disclosure_level=disclosure_level,
        disclose_reward_table=disclose_reward_table,
    )
    mem = resolve_worker_memory(worker_memory)
    diff = problem_difficulty  # validated by caller / resolve_problem_difficulty

    names = default_worker_names(n_workers)
    per_worker = resolve_worker_models(n_workers, model=model, models=models)
    mcp = build_leetcode_mcp_toolset() if include_leetcode_mcp else None
    # Only advertise MCP tools in the prompt if the toolset actually loaded.
    mcp_available = mcp is not None

    workers = [
        build_worker(
            name,
            mid,
            disclosure_level=level,
            leetcode_mcp=mcp_available,
            worker_memory=mem,
            problem_difficulty=diff,
            extra_tools=[mcp] if mcp else None,
        )
        for name, mid in zip(names, per_worker, strict=True)
    ]
    worker_fanout = tuple(workers)
    join_round = JoinNode(name="join_round")

    return Workflow(
        name="leetcode_arena",
        edges=[
            ("START", worker_fanout, join_round, round_controller),
            (round_controller, {"continue": worker_fanout, "done": arena_complete}),
        ],
    )
