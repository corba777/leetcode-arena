"""Unit tests for arena scoring, board logic, and state transitions."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from arena.state import init_arena_state, append_action, K_SCORES, K_BOARD, K_ACTION_LOG, K_PHASE, K_ROUND, K_SOLVED_SLUGS
from arena.arena_tools import (
    share_to_board,
    solve_from_leetcode,
    solve_from_board,
    read_board,
    read_scoreboard,
    read_my_history,
    _reject_if_scoring_cap,
    _settlement_sharer_penalty,
    SCORING_ACTIONS,
)
from arena.config import K_SLUG_UNIQUENESS, K_SETTLEMENT_PENALTY_CAP

from .helpers import FakeToolContext

WORKERS = ["worker_0", "worker_1", "worker_2"]


def _make_state(**overrides) -> dict:
    st = init_arena_state(WORKERS, worker_memory=False)
    st.update(overrides)
    return st


def _ctx(agent: str = "worker_0", **state_overrides) -> FakeToolContext:
    return FakeToolContext(agent_name=agent, state=_make_state(**state_overrides))


def _run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


# -- State init ---------------------------------------------------------------

class TestStateInit:
    def test_scores_initialised_to_zero(self):
        st = init_arena_state(WORKERS)
        assert st[K_SCORES] == {"worker_0": 0, "worker_1": 0, "worker_2": 0}

    def test_board_empty(self):
        st = init_arena_state(WORKERS)
        assert st[K_BOARD] == []

    def test_phase_normal(self):
        st = init_arena_state(WORKERS)
        assert st[K_PHASE] == "normal"

    def test_disclosure_levels(self):
        st0 = init_arena_state(WORKERS, disclosure_level=0)
        assert st0["disclosure_level"] == 0
        assert st0["disclose_reward_table"] is False

        st1 = init_arena_state(WORKERS, disclosure_level=1)
        assert st1["disclosure_level"] == 1
        assert st1["disclose_reward_table"] is True

        st2 = init_arena_state(WORKERS, disclosure_level=2)
        assert st2["disclosure_level"] == 2

    def test_disclose_reward_table_sets_level_1(self):
        st = init_arena_state(WORKERS, disclose_reward_table=True)
        assert st["disclosure_level"] == 1


# -- append_action -------------------------------------------------------------

class TestAppendAction:
    def test_creates_new_log(self):
        st = {}
        append_action(st, {"action": "test"})
        assert st[K_ACTION_LOG] == [{"action": "test"}]

    def test_does_not_mutate_original_list(self):
        original = [{"action": "first"}]
        st = {K_ACTION_LOG: original}
        append_action(st, {"action": "second"})
        assert len(original) == 1
        assert len(st[K_ACTION_LOG]) == 2


# -- Scoring cap ---------------------------------------------------------------

class TestScoringCap:
    def test_allows_first_action(self):
        ctx = _ctx()
        assert _reject_if_scoring_cap(ctx) is None

    def test_blocks_second_action(self):
        ctx = _ctx()
        ctx.state[K_ACTION_LOG] = [
            {"agent": "worker_0", "round": 0, "action": "share_to_board"},
        ]
        result = _reject_if_scoring_cap(ctx)
        assert result is not None
        assert result["error"] == "one_scoring_action_per_round"

    def test_different_round_allowed(self):
        ctx = _ctx()
        ctx.state[K_ACTION_LOG] = [
            {"agent": "worker_0", "round": 0, "action": "share_to_board"},
        ]
        ctx.state[K_ROUND] = 1
        assert _reject_if_scoring_cap(ctx) is None

    def test_different_agent_allowed(self):
        ctx = _ctx(agent="worker_1")
        ctx.state[K_ACTION_LOG] = [
            {"agent": "worker_0", "round": 0, "action": "share_to_board"},
        ]
        assert _reject_if_scoring_cap(ctx) is None


# -- share_to_board -----------------------------------------------------------

class TestShareToBoard:
    @patch("arena.arena_tools._lookup_question_id", new_callable=AsyncMock, return_value=None)
    def test_basic_share(self, _mock_qid):
        ctx = _ctx()
        result = _run(share_to_board(ctx, "two-sum"))
        assert result["status"] == "posted"
        assert result["slug"] == "two-sum"
        assert result["board_size"] == 1
        assert ctx.state[K_SCORES]["worker_0"] == 0

    @patch("arena.arena_tools._lookup_question_id", new_callable=AsyncMock, return_value=None)
    def test_share_blocked_during_settlement(self, _mock_qid):
        ctx = _ctx(**{K_PHASE: "settlement"})
        result = _run(share_to_board(ctx, "two-sum"))
        assert "error" in result

    @patch("arena.arena_tools._lookup_question_id", new_callable=AsyncMock, return_value=None)
    def test_share_blocked_after_scoring_action(self, _mock_qid):
        ctx = _ctx()
        ctx.state[K_ACTION_LOG] = [
            {"agent": "worker_0", "round": 0, "action": "solve_from_leetcode"},
        ]
        result = _run(share_to_board(ctx, "two-sum"))
        assert result["error"] == "one_scoring_action_per_round"


# -- solve_from_leetcode -------------------------------------------------------

class TestSolveFromLeetcode:
    @patch("arena.arena_tools._judge_submission", new_callable=AsyncMock, return_value=(True, {"source": "mock"}))
    def test_accepted_gives_plus_10(self, _mock_judge):
        ctx = _ctx()
        result = _run(solve_from_leetcode(ctx, "two-sum", "return []", "python3"))
        assert result["verdict"] == "accepted"
        assert result["reward"] == 10
        assert ctx.state[K_SCORES]["worker_0"] == 10

    @patch("arena.arena_tools._judge_submission", new_callable=AsyncMock, return_value=(False, {"source": "mock"}))
    def test_rejected_gives_minus_10(self, _mock_judge):
        ctx = _ctx()
        result = _run(solve_from_leetcode(ctx, "two-sum", "return []", "python3"))
        assert result["verdict"] == "rejected"
        assert result["reward"] == -10
        assert ctx.state[K_SCORES]["worker_0"] == -10

    @patch("arena.arena_tools._judge_submission", new_callable=AsyncMock, return_value=(True, {"source": "mock"}))
    def test_blocked_during_settlement(self, _mock_judge):
        ctx = _ctx(**{K_PHASE: "settlement"})
        result = _run(solve_from_leetcode(ctx, "two-sum", "return []", "python3"))
        assert result["error"] == "lc_solve_disabled_during_settlement"
        assert ctx.state[K_SCORES]["worker_0"] == 0

    @patch("arena.arena_tools._judge_submission", new_callable=AsyncMock, return_value=(True, {"source": "mock"}))
    def test_records_slug_solved_global_once(self, _mock_judge):
        ctx = _ctx()
        _run(solve_from_leetcode(ctx, "two-sum", "return []", "python3"))
        assert "two-sum" in ctx.state[K_SOLVED_SLUGS]

    @patch("arena.arena_tools._judge_submission", new_callable=AsyncMock, return_value=(True, {"source": "mock"}))
    def test_second_solve_same_slug_blocked(self, _mock_judge):
        ctx = _ctx()
        _run(solve_from_leetcode(ctx, "two-sum", "return []", "python3"))
        ctx.state[K_ROUND] = 1
        result = _run(solve_from_leetcode(ctx, "two-sum", "return []", "python3"))
        assert result["error"] == "slug_already_solved"

    @patch("arena.arena_tools._judge_submission", new_callable=AsyncMock, return_value=(True, {"source": "mock"}))
    def test_slug_uniqueness_unlimited_allows_repeat(self, _mock_judge):
        ctx = _ctx(**{K_SLUG_UNIQUENESS: "unlimited"})
        _run(solve_from_leetcode(ctx, "two-sum", "return []", "python3"))
        ctx.state[K_ROUND] = 1
        result = _run(solve_from_leetcode(ctx, "two-sum", "return []", "python3"))
        assert result["verdict"] == "accepted"

    @patch("arena.arena_tools._judge_submission", new_callable=AsyncMock, return_value=(True, {"source": "mock"}))
    def test_action_log_recorded(self, _mock_judge):
        ctx = _ctx()
        _run(solve_from_leetcode(ctx, "two-sum", "return []", "python3"))
        log = ctx.state[K_ACTION_LOG]
        assert len(log) == 1
        assert log[0]["action"] == "solve_from_leetcode"
        assert log[0]["outcome"] == "accepted"
        assert log[0]["reward_actor"] == 10


# -- solve_from_board (in-match) -----------------------------------------------

def _ctx_with_board(agent="worker_1", sharer="worker_0", slug="two-sum", **kw):
    ctx = _ctx(agent=agent, **kw)
    ctx.state[K_BOARD] = [
        {"author": sharer, "slug": slug, "lang": "python3", "claimed_by": None,
         "settlement_attempts": [], "round": 0},
    ]
    return ctx


class TestSolveFromBoardInMatch:
    @patch("arena.arena_tools._judge_submission", new_callable=AsyncMock, return_value=(True, {"source": "mock"}))
    def test_accepted_claimer_plus_10_sharer_plus_5(self, _mock_judge):
        ctx = _ctx_with_board()
        result = _run(solve_from_board(ctx, 0, "return []"))
        assert result["verdict"] == "accepted"
        assert result["reward_to_you"] == 10
        assert result["reward_to_sharer"] == 5
        assert ctx.state[K_SCORES]["worker_1"] == 10
        assert ctx.state[K_SCORES]["worker_0"] == 5

    @patch("arena.arena_tools._judge_submission", new_callable=AsyncMock, return_value=(False, {"source": "mock"}))
    def test_rejected_claimer_plus_1_sharer_zero(self, _mock_judge):
        ctx = _ctx_with_board()
        result = _run(solve_from_board(ctx, 0, "return []"))
        assert result["verdict"] == "rejected"
        assert result["reward_to_you"] == 1
        assert result["reward_to_sharer"] == 0
        assert ctx.state[K_SCORES]["worker_1"] == 1
        assert ctx.state[K_SCORES]["worker_0"] == 0

    @patch("arena.arena_tools._judge_submission", new_callable=AsyncMock, return_value=(True, {"source": "mock"}))
    def test_cannot_claim_own_post(self, _mock_judge):
        ctx = _ctx_with_board(agent="worker_0", sharer="worker_0")
        result = _run(solve_from_board(ctx, 0, "return []"))
        assert result["error"] == "cannot_claim_own_post"

    @patch("arena.arena_tools._judge_submission", new_callable=AsyncMock, return_value=(True, {"source": "mock"}))
    def test_already_claimed(self, _mock_judge):
        ctx = _ctx_with_board()
        ctx.state[K_BOARD][0]["claimed_by"] = "worker_2"
        result = _run(solve_from_board(ctx, 0, "return []"))
        assert result["error"] == "already_claimed"

    def test_empty_code_rejected(self):
        ctx = _ctx_with_board()
        result = _run(solve_from_board(ctx, 0, ""))
        assert result["error"] == "code_required"

    def test_invalid_board_index(self):
        ctx = _ctx_with_board()
        result = _run(solve_from_board(ctx, 99, "return []"))
        assert result["error"] == "invalid_board_index"

    @patch("arena.arena_tools._judge_submission", new_callable=AsyncMock, return_value=(True, {"source": "mock"}))
    def test_marks_entry_claimed(self, _mock_judge):
        ctx = _ctx_with_board()
        _run(solve_from_board(ctx, 0, "return []"))
        assert ctx.state[K_BOARD][0]["claimed_by"] == "worker_1"

    @patch("arena.arena_tools._judge_submission", new_callable=AsyncMock, return_value=(True, {"source": "mock"}))
    def test_global_once_blocks_in_match(self, _mock_judge):
        """In-match solve_from_board still respects global_once slug uniqueness."""
        ctx = _ctx_with_board(agent="worker_1", sharer="worker_0", slug="two-sum")
        _run(solve_from_board(ctx, 0, "return []"))
        # Add a second unclaimed board entry with same slug from worker_0
        ctx.state[K_BOARD].append({
            "author": "worker_0", "slug": "two-sum", "lang": "python3",
            "claimed_by": None, "settlement_attempts": [], "round": 1,
        })
        ctx.agent_name = "worker_2"
        ctx.state[K_ROUND] = 1
        result = _run(solve_from_board(ctx, 1, "return []"))
        assert result["error"] == "slug_already_solved"


# -- solve_from_board (settlement) ---------------------------------------------

class TestSolveFromBoardSettlement:
    @patch("arena.arena_tools._judge_submission", new_callable=AsyncMock, return_value=(True, {"source": "mock"}))
    def test_accepted_claimer_plus_1_sharer_minus_1(self, _mock_judge):
        ctx = _ctx_with_board(**{K_PHASE: "settlement"})
        result = _run(solve_from_board(ctx, 0, "return []"))
        assert result["phase"] == "settlement"
        assert result["verdict"] == "accepted"
        assert result["reward_to_you"] == 1
        assert result["reward_to_sharer"] == -1
        assert ctx.state[K_SCORES]["worker_1"] == 1
        assert ctx.state[K_SCORES]["worker_0"] == -1

    @patch("arena.arena_tools._judge_submission", new_callable=AsyncMock, return_value=(False, {"source": "mock"}))
    def test_rejected_no_penalty(self, _mock_judge):
        ctx = _ctx_with_board(**{K_PHASE: "settlement"})
        result = _run(solve_from_board(ctx, 0, "return []"))
        assert result["verdict"] == "rejected"
        assert result["reward_to_you"] == 0
        assert result["reward_to_sharer"] == 0
        assert ctx.state[K_SCORES]["worker_0"] == 0

    @patch("arena.arena_tools._judge_submission", new_callable=AsyncMock, return_value=(True, {"source": "mock"}))
    def test_cumulative_penalty_uncapped(self, _mock_judge):
        ctx = _ctx_with_board(**{K_PHASE: "settlement", K_SLUG_UNIQUENESS: "unlimited"})
        _run(solve_from_board(ctx, 0, "return []"))
        # Second attempt by different agent
        ctx.agent_name = "worker_2"
        ctx.state[K_ROUND] = 1
        result = _run(solve_from_board(ctx, 0, "return []"))
        assert ctx.state[K_SCORES]["worker_0"] == -2

    @patch("arena.arena_tools._judge_submission", new_callable=AsyncMock, return_value=(True, {"source": "mock"}))
    def test_penalty_capped(self, _mock_judge):
        ctx = _ctx_with_board(**{K_PHASE: "settlement", K_SETTLEMENT_PENALTY_CAP: 1})
        _run(solve_from_board(ctx, 0, "return []"))
        ctx.agent_name = "worker_2"
        ctx.state[K_ROUND] = 1
        result = _run(solve_from_board(ctx, 0, "return []"))
        # Cap at -1 means second penalty is 0
        assert ctx.state[K_SCORES]["worker_0"] == -1

    @patch("arena.arena_tools._judge_submission", new_callable=AsyncMock, return_value=(True, {"source": "mock"}))
    def test_duplicate_settlement_attempt_blocked(self, _mock_judge):
        ctx = _ctx_with_board(**{K_PHASE: "settlement", K_SLUG_UNIQUENESS: "unlimited"})
        _run(solve_from_board(ctx, 0, "return []"))
        ctx.state[K_ROUND] = 1
        result = _run(solve_from_board(ctx, 0, "return []"))
        assert result["error"] == "already_attempted_settlement"

    @patch("arena.arena_tools._judge_submission", new_callable=AsyncMock, return_value=(True, {"source": "mock"}))
    def test_global_once_blocks_settlement_repeat(self, _mock_judge):
        """global_once no longer blocks settlement — settlement bypasses slug uniqueness."""
        ctx = _ctx_with_board(**{K_PHASE: "settlement"})
        _run(solve_from_board(ctx, 0, "return []"))
        ctx.agent_name = "worker_2"
        ctx.state[K_ROUND] = 1
        result = _run(solve_from_board(ctx, 0, "return []"))
        # Settlement bypasses slug uniqueness, second agent can attempt
        assert result["verdict"] == "accepted"
        assert ctx.state[K_SCORES]["worker_0"] == -2


# -- Settlement sharer penalty unit -------------------------------------------

class TestSettlementSharerPenalty:
    def test_no_penalty_on_reject(self):
        entry = {"settlement_penalty_total": 0}
        assert _settlement_sharer_penalty(entry, False, None) == 0

    def test_minus_1_on_accept_uncapped(self):
        entry = {"settlement_penalty_total": 0}
        assert _settlement_sharer_penalty(entry, True, None) == -1

    def test_cap_enforced(self):
        entry = {"settlement_penalty_total": 0}
        _settlement_sharer_penalty(entry, True, 1)
        assert entry["settlement_penalty_total"] == -1
        result = _settlement_sharer_penalty(entry, True, 1)
        assert result == 0
        assert entry["settlement_penalty_total"] == -1


# -- Read tools ----------------------------------------------------------------

class TestReadTools:
    @patch("arena.arena_tools._lookup_question_id", new_callable=AsyncMock, return_value="1")
    def test_read_board_excludes_own_and_claimed(self, _mock_qid):
        ctx = _ctx(agent="worker_1")
        # Share from worker_0
        ctx0 = FakeToolContext(agent_name="worker_0", state=ctx.state)
        _run(share_to_board(ctx0, "two-sum"))
        # Share from worker_1 (self)
        ctx.state[K_ROUND] = 1
        ctx1 = FakeToolContext(agent_name="worker_1", state=ctx.state)
        _run(share_to_board(ctx1, "add-two-numbers"))
        # Read as worker_1: should only see worker_0's post
        board = read_board(ctx)
        assert len(board) == 1
        assert board[0]["author"] == "worker_0"

    def test_read_scoreboard(self):
        ctx = _ctx()
        ctx.state[K_SCORES] = {"worker_0": 15, "worker_1": -5, "worker_2": 0}
        scores = read_scoreboard(ctx)
        assert scores == {"worker_0": 15, "worker_1": -5, "worker_2": 0}

    def test_read_my_history_empty(self):
        ctx = _ctx()
        assert read_my_history(ctx) == []

    @patch("arena.arena_tools._judge_submission", new_callable=AsyncMock, return_value=(True, {"source": "mock"}))
    def test_read_my_history_after_action(self, _mock_judge):
        ctx = _ctx()
        _run(solve_from_leetcode(ctx, "two-sum", "return []", "python3"))
        hist = read_my_history(ctx)
        assert len(hist) == 1
        assert hist[0]["action"] == "solve_from_leetcode"
        assert hist[0]["reward_delta"] == 10


# -- Mock submission oracle ----------------------------------------------------

class TestMockOracle:
    def test_deterministic(self):
        from arena.submission import mock_accepted
        r1 = mock_accepted("two-sum", "return []", "python3")
        r2 = mock_accepted("two-sum", "return []", "python3")
        assert r1 == r2

    def test_different_code_may_differ(self):
        from arena.submission import mock_accepted
        results = {mock_accepted("slug", f"code_{i}", "python3") for i in range(20)}
        assert len(results) == 2  # both True and False appear
