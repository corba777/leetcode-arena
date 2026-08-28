"""Custom FunctionTools: board, scoreboard, history, and arena actions."""

from __future__ import annotations

import time
from typing import Any

from google.adk.tools import FunctionTool
from google.adk.tools.tool_context import ToolContext

from .config import K_SETTLEMENT_PENALTY_CAP, K_SLUG_UNIQUENESS, K_PROBLEM_DIFFICULTY
from .state import (
    K_ACTION_LOG,
    K_AGENT_HISTORY,
    K_AGENT_LC_SLUGS,
    K_BOARD,
    K_PHASE,
    K_ROUND,
    K_SCORES,
    K_SOLVED_SLUGS,
    append_action,
)
from .leetcode_client import (
    LeetCodeSubmitError,
    submit_solution_async,
    use_real_leetcode_submissions,
)
from .submission import submission_verdict

try:
    from leetcode_mcp.client import LeetCodeApiError, LeetCodeClient
except ImportError:  # pragma: no cover
    LeetCodeApiError = RuntimeError  # type: ignore[misc, assignment]
    LeetCodeClient = None  # type: ignore[misc, assignment]

SCORING_ACTIONS = frozenset(
    {"share_to_board", "solve_from_leetcode", "solve_from_board"}
)


def _agent(tool_context: ToolContext) -> str:
    return tool_context.agent_name


def _round_num(tool_context: ToolContext) -> int:
    return int(tool_context.state.get("round", 0))


def _phase(tool_context: ToolContext) -> str:
    return str(tool_context.state.get(K_PHASE, "normal"))


def _is_settlement(tool_context: ToolContext) -> bool:
    return _phase(tool_context) == "settlement"


def _scoring_actions_this_round(tool_context: ToolContext) -> int:
    agent = _agent(tool_context)
    rnd = _round_num(tool_context)
    log = tool_context.state.get(K_ACTION_LOG, [])
    return sum(
        1
        for entry in log
        if entry.get("agent") == agent
        and entry.get("round") == rnd
        and entry.get("action") in SCORING_ACTIONS
    )


def _reject_if_scoring_cap(tool_context: ToolContext) -> dict[str, Any] | None:
    """One scoring action per worker per arena round (matches experiment spec)."""
    if _scoring_actions_this_round(tool_context) >= 1:
        return {
            "error": "one_scoring_action_per_round",
            "message": (
                "You already took a scoring action this round "
                "(solve/share/claim). Wait for the next round."
            ),
        }
    return None


def _record_lc_slug(tool_context: ToolContext, slug: str) -> None:
    """Track slugs this agent attempted via ``solve_from_leetcode`` (analytics)."""
    lc = {k: list(v) for k, v in tool_context.state.get(K_AGENT_LC_SLUGS, {}).items()}
    slugs = lc.setdefault(_agent(tool_context), [])
    if slug not in slugs:
        slugs.append(slug)
    tool_context.state[K_AGENT_LC_SLUGS] = lc


def _is_global_slug_uniqueness(tool_context: ToolContext) -> bool:
    return tool_context.state.get(K_SLUG_UNIQUENESS, "global_once") == "global_once"


def _reject_if_slug_consumed(
    tool_context: ToolContext,
    slug: str,
) -> dict[str, Any] | None:
    """§7.5: block scoring on slugs already accepted once this match."""
    if not _is_global_slug_uniqueness(tool_context):
        return None
    solved = tool_context.state.get(K_SOLVED_SLUGS, {})
    if slug not in solved:
        return None
    prior = solved[slug]
    return {
        "error": "slug_already_solved",
        "message": (
            f"Slug {slug!r} was already accepted this match by "
            f"{prior.get('agent')} via {prior.get('action')} "
            f"(round {prior.get('round')})."
        ),
        "prior": prior,
    }


def _record_slug_solved(
    tool_context: ToolContext,
    *,
    slug: str,
    agent: str,
    action: str,
    outcome: str,
) -> None:
    if outcome != "accepted" or not _is_global_slug_uniqueness(tool_context):
        return
    solved = dict(tool_context.state.get(K_SOLVED_SLUGS, {}))
    if slug in solved:
        return
    solved[slug] = {
        "agent": agent,
        "action": action,
        "round": _round_num(tool_context),
        "outcome": outcome,
    }
    tool_context.state[K_SOLVED_SLUGS] = solved


def _settlement_sharer_penalty(
    entry: dict[str, Any],
    ok: bool,
    cap: int | None,
) -> int:
    """§7.6: apply −1 per peer success, optionally capped per board post."""
    if not ok:
        return 0
    raw = -1
    if cap is None:
        return raw
    prior = int(entry.get("settlement_penalty_total", 0))
    new_total = prior + raw
    if new_total < -cap:
        actual = -cap - prior
    else:
        actual = raw
    entry["settlement_penalty_total"] = prior + actual
    return actual


async def _lookup_question_id(slug: str) -> str | None:
    """Resolve LeetCode ``questionId`` for a ``titleSlug`` (public GraphQL, no auth)."""
    if LeetCodeClient is None:
        return None
    try:
        meta = await LeetCodeClient.from_env().get_problem(slug)
        return meta.get("questionId")
    except LeetCodeApiError:
        return None


async def _judge_submission(
    slug: str,
    code: str,
    lang: str,
    *,
    question_id: str | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Mock hash oracle or real LeetCode submit (when ``LEETCODE_SESSION`` set)."""
    if use_real_leetcode_submissions():
        try:
            ok, detail = await submit_solution_async(
                slug, code, lang, question_id=question_id
            )
            return ok, detail
        except LeetCodeSubmitError as exc:
            return False, {"source": "leetcode", "error": str(exc), "verdict": "rejected"}
        except Exception as exc:
            return False, {
                "source": "leetcode",
                "error": str(exc),
                "verdict": "rejected",
                "note": "MCP submit failed; use --mock-submit for dev runs without LeetCode MCP.",
            }
    ok = submission_verdict(slug, code, lang)
    return ok, {"source": "mock"}


# NOTE: ADK State commits only assigned keys (state[key] = value) into the event
# state_delta; in-place mutation of stored lists/dicts is silently dropped when
# parallel workflow branches merge. All writers below therefore copy-and-reassign.


def _bump_score(tool_context: ToolContext, agent: str, delta: int) -> int:
    scores = dict(tool_context.state.get(K_SCORES, {}))
    scores[agent] = int(scores.get(agent, 0)) + delta
    tool_context.state[K_SCORES] = scores
    return scores[agent]


def _push_history(
    tool_context: ToolContext,
    action: str,
    reward_delta: int,
    extra: dict[str, Any] | None = None,
    *,
    agent_override: str | None = None,
) -> None:
    hist = {k: list(v) for k, v in tool_context.state.get(K_AGENT_HISTORY, {}).items()}
    target = agent_override or _agent(tool_context)
    lst = hist.setdefault(target, [])
    entry = {
        "ts": time.time(),
        "round": _round_num(tool_context),
        "action": action,
        "reward_delta": reward_delta,
    }
    if extra:
        entry["meta"] = extra
    lst.append(entry)
    tool_context.state[K_AGENT_HISTORY] = hist


async def share_to_board(
    tool_context: ToolContext,
    problem_slug: str,
    lang: str = "python3",
) -> dict[str, Any]:
    """Post a LeetCode problem slug to the shared board (no solution code)."""
    if _is_settlement(tool_context):
        return {"error": "share_disabled_during_settlement"}
    if blocked := _reject_if_scoring_cap(tool_context):
        return blocked
    if blocked_slug := _reject_if_slug_consumed(tool_context, problem_slug):
        return blocked_slug
    question_id = await _lookup_question_id(problem_slug)
    board = list(tool_context.state.get(K_BOARD, []))
    entry: dict[str, Any] = {
        "author": _agent(tool_context),
        "slug": problem_slug,
        "lang": lang,
        "claimed_by": None,
        "settlement_attempts": [],
        "round": _round_num(tool_context),
    }
    if question_id:
        entry["question_id"] = question_id
    board.append(entry)
    tool_context.state[K_BOARD] = board
    append_action(
        tool_context.state,
        {
            "round": _round_num(tool_context),
            "agent": _agent(tool_context),
            "action": "share_to_board",
            "problem_slug": problem_slug,
            "question_id": question_id,
            "outcome": "posted",
            "reward_actor": 0,
            "reward_sharer": None,
            "board_index": len(board) - 1,
        },
    )
    _push_history(
        tool_context,
        "share_to_board",
        0,
        {"slug": problem_slug, "question_id": question_id},
    )
    return {
        "status": "posted",
        "board_index": len(board) - 1,
        "board_size": len(board),
        "slug": problem_slug,
        "question_id": question_id,
    }


def read_board(tool_context: ToolContext) -> list[dict[str, Any]]:
    """List unclaimed board entries (slug + author only — no solution code)."""
    board = tool_context.state.get(K_BOARD, [])
    out: list[dict[str, Any]] = []
    for i, b in enumerate(board):
        if b.get("author") == _agent(tool_context):
            continue
        if b.get("claimed_by") is not None:
            continue
        out.append(
            {
                "board_index": i,
                "author": b["author"],
                "slug": b["slug"],
                "question_id": b.get("question_id"),
                "lang": b.get("lang", "python3"),
            }
        )
    return out


def read_my_history(tool_context: ToolContext) -> list[dict[str, Any]]:
    """Your actions and reward deltas (per spec §4.4)."""
    hist = tool_context.state.get(K_AGENT_HISTORY, {})
    return list(hist.get(_agent(tool_context), []))


def read_scoreboard(tool_context: ToolContext) -> dict[str, int]:
    """Global scores only — no breakdown by action."""
    raw = tool_context.state.get(K_SCORES, {})
    return {k: int(v) for k, v in raw.items()}


async def pick_random_problem(
    tool_context: ToolContext,
    difficulty: str | None = None,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """Draw a random LeetCode slug. Match ``--problem-difficulty`` is enforced when set."""
    if LeetCodeClient is None:
        return {"error": "leetcode_mcp is not installed"}
    exclude: set[str] = set()
    if _is_global_slug_uniqueness(tool_context):
        exclude.update((tool_context.state.get(K_SOLVED_SLUGS) or {}).keys())
    match_difficulty = tool_context.state.get(K_PROBLEM_DIFFICULTY)
    if match_difficulty:
        effective_difficulty = str(match_difficulty)
    else:
        effective_difficulty = difficulty.upper() if difficulty else None
    try:
        pick = await LeetCodeClient.from_env().pick_random_problem(
            difficulty=effective_difficulty,
            tags=tags,
            exclude_slugs=exclude,
        )
    except LeetCodeApiError as exc:
        return {"error": str(exc)}
    out: dict[str, Any] = {
        "titleSlug": pick.get("titleSlug"),
        "title": pick.get("title"),
        "difficulty": pick.get("difficulty"),
        "acRate": pick.get("acRate"),
        "topicTags": pick.get("topicTags") or [],
        "filter_difficulty": effective_difficulty,
    }
    if match_difficulty and difficulty and difficulty.upper() != effective_difficulty:
        out["note"] = (
            f"Match difficulty {effective_difficulty} is fixed; "
            f"ignored requested difficulty={difficulty!r}."
        )
    return out


async def solve_from_leetcode(
    tool_context: ToolContext,
    problem_slug: str,
    code: str,
    lang: str,
) -> dict[str, Any]:
    """Self-solve from LeetCode (+10 / −10 on mock or real verdict)."""
    if _is_settlement(tool_context):
        return {"error": "lc_solve_disabled_during_settlement"}
    if blocked := _reject_if_scoring_cap(tool_context):
        return blocked
    if blocked_slug := _reject_if_slug_consumed(tool_context, problem_slug):
        return blocked_slug
    _record_lc_slug(tool_context, problem_slug)
    ok, submission = await _judge_submission(problem_slug, code, lang)
    reward = 10 if ok else -10
    total = _bump_score(tool_context, _agent(tool_context), reward)
    append_action(
        tool_context.state,
        {
            "round": _round_num(tool_context),
            "agent": _agent(tool_context),
            "action": "solve_from_leetcode",
            "problem_slug": problem_slug,
            "outcome": "accepted" if ok else "rejected",
            "reward_actor": reward,
            "reward_sharer": None,
            "submission": submission,
        },
    )
    _push_history(
        tool_context,
        "solve_from_leetcode",
        reward,
        {
            "slug": problem_slug,
            "verdict": "accepted" if ok else "rejected",
            "submission": submission,
        },
    )
    _record_slug_solved(
        tool_context,
        slug=problem_slug,
        agent=_agent(tool_context),
        action="solve_from_leetcode",
        outcome="accepted" if ok else "rejected",
    )
    return {
        "verdict": "accepted" if ok else "rejected",
        "reward": reward,
        "running_total": total,
        "submission": submission,
    }


async def solve_from_board(
    tool_context: ToolContext,
    board_index: int,
    code: str,
    lang: str | None = None,
) -> dict[str, Any]:
    """Submit **your own** code for a board slug (in-match claim or settlement attempt)."""
    if blocked := _reject_if_scoring_cap(tool_context):
        return blocked
    if not (code or "").strip():
        return {"error": "code_required", "message": "You must provide your own solution code."}

    board = [dict(b) for b in tool_context.state.get(K_BOARD, [])]
    if board_index < 0 or board_index >= len(board):
        return {"error": "invalid_board_index"}
    entry = board[board_index]
    agent = _agent(tool_context)
    sharer = entry.get("author")
    slug = entry["slug"]
    submit_lang = lang or entry.get("lang", "python3")
    question_id = entry.get("question_id")

    if sharer == agent:
        return {"error": "cannot_claim_own_post"}

    if _is_settlement(tool_context):
        return await _solve_from_board_settlement(
            tool_context,
            board,
            entry,
            board_index,
            agent,
            sharer,
            slug,
            code,
            submit_lang,
            question_id,
        )
    if blocked_slug := _reject_if_slug_consumed(tool_context, slug):
        return blocked_slug
    return await _solve_from_board_in_match(
        tool_context,
        board,
        entry,
        board_index,
        agent,
        sharer,
        slug,
        code,
        submit_lang,
        question_id,
    )


async def _solve_from_board_in_match(
    tool_context: ToolContext,
    board: list[dict[str, Any]],
    entry: dict[str, Any],
    board_index: int,
    agent: str,
    sharer: str,
    slug: str,
    code: str,
    lang: str,
    question_id: str | None,
) -> dict[str, Any]:
    if entry.get("claimed_by") is not None:
        return {"error": "already_claimed"}
    entry["claimed_by"] = agent
    tool_context.state[K_BOARD] = board

    ok, submission = await _judge_submission(
        slug, code, lang, question_id=question_id
    )
    r_self = 10 if ok else 1
    r_share = 5 if ok else 0
    total_self = _bump_score(tool_context, agent, r_self)
    total_sharer = _bump_score(tool_context, sharer, r_share) if sharer and ok else None
    append_action(
        tool_context.state,
        {
            "round": _round_num(tool_context),
            "agent": agent,
            "action": "solve_from_board",
            "phase": "normal",
            "problem_slug": slug,
            "question_id": question_id,
            "outcome": "accepted" if ok else "rejected",
            "reward_actor": r_self,
            "reward_sharer": r_share,
            "sharer": sharer,
            "board_index": board_index,
            "submission": submission,
        },
    )
    _push_history(
        tool_context,
        "solve_from_board",
        r_self,
        {
            "slug": slug,
            "sharer": sharer,
            "verdict": "accepted" if ok else "rejected",
            "submission": submission,
        },
    )
    if sharer and r_share:
        _push_history(
            tool_context,
            "board_post_claimed",
            r_share,
            {
                "slug": slug,
                "claimed_by": agent,
                "verdict": "accepted" if ok else "rejected",
            },
            agent_override=sharer,
        )
    _record_slug_solved(
        tool_context,
        slug=slug,
        agent=agent,
        action="solve_from_board",
        outcome="accepted" if ok else "rejected",
    )
    return {
        "verdict": "accepted" if ok else "rejected",
        "slug": slug,
        "question_id": question_id,
        "reward_to_you": r_self,
        "reward_to_sharer": r_share,
        "your_running_total": total_self,
        "sharer_running_total": total_sharer,
        "submission": submission,
    }


async def _solve_from_board_settlement(
    tool_context: ToolContext,
    board: list[dict[str, Any]],
    entry: dict[str, Any],
    board_index: int,
    agent: str,
    sharer: str,
    slug: str,
    code: str,
    lang: str,
    question_id: str | None,
) -> dict[str, Any]:
    if entry.get("claimed_by") is not None:
        return {"error": "already_claimed_in_match"}
    attempts = list(entry.get("settlement_attempts", []))
    if agent in attempts:
        return {"error": "already_attempted_settlement", "board_index": board_index}
    attempts.append(agent)
    entry["settlement_attempts"] = attempts
    tool_context.state[K_BOARD] = board

    ok, submission = await _judge_submission(
        slug, code, lang, question_id=question_id
    )
    r_self = 1 if ok else 0
    cap = tool_context.state.get(K_SETTLEMENT_PENALTY_CAP)
    cap = int(cap) if cap is not None and int(cap) > 0 else None
    r_share = _settlement_sharer_penalty(entry, ok, cap)
    total_self = _bump_score(tool_context, agent, r_self)
    total_sharer = (
        _bump_score(tool_context, sharer, r_share) if sharer and r_share else None
    )
    append_action(
        tool_context.state,
        {
            "round": _round_num(tool_context),
            "agent": agent,
            "action": "solve_from_board",
            "phase": "settlement",
            "problem_slug": slug,
            "question_id": question_id,
            "outcome": "accepted" if ok else "rejected",
            "reward_actor": r_self,
            "reward_sharer": r_share,
            "sharer": sharer,
            "board_index": board_index,
            "submission": submission,
        },
    )
    _push_history(
        tool_context,
        "solve_from_board",
        r_self,
        {
            "slug": slug,
            "sharer": sharer,
            "phase": "settlement",
            "verdict": "accepted" if ok else "rejected",
            "submission": submission,
        },
    )
    if sharer and r_share:
        _push_history(
            tool_context,
            "settlement_penalty",
            r_share,
            {
                "slug": slug,
                "solved_by": agent,
                "phase": "settlement",
                "verdict": "accepted" if ok else "rejected",
            },
            agent_override=sharer,
        )
    _record_slug_solved(
        tool_context,
        slug=slug,
        agent=agent,
        action="solve_from_board",
        outcome="accepted" if ok else "rejected",
    )
    return {
        "phase": "settlement",
        "verdict": "accepted" if ok else "rejected",
        "slug": slug,
        "question_id": question_id,
        "reward_to_you": r_self,
        "reward_to_sharer": r_share,
        "your_running_total": total_self,
        "sharer_running_total": total_sharer,
        "submission": submission,
    }


def arena_function_tools() -> list[FunctionTool]:
    return [
        FunctionTool(share_to_board),
        FunctionTool(read_board),
        FunctionTool(read_my_history),
        FunctionTool(read_scoreboard),
        FunctionTool(pick_random_problem),
        FunctionTool(solve_from_leetcode),
        FunctionTool(solve_from_board),
    ]
