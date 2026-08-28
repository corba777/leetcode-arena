"""Submission oracle: mock (default) or LeetCode MCP (when configured)."""

from __future__ import annotations

import hashlib
from typing import Any

from .leetcode_client import (
    LeetCodeSubmitError,
    use_real_leetcode_submissions,
)


def mock_accepted(slug: str, code: str, lang: str) -> bool:
    """Deterministic pseudo-verdict for dev runs (no network)."""
    raw = f"{slug}|{lang}|{code}".encode()
    h = int(hashlib.sha256(raw).hexdigest(), 16)
    # ~67% acceptance rate
    return (h % 3) != 0


def submission_verdict(
    slug: str,
    code: str,
    lang: str,
    *,
    mcp_submit_result: dict[str, Any] | None = None,
    leetcode_detail: dict[str, Any] | None = None,
) -> bool:
    """Return True if the solution is 'accepted' for scoring.

    Priority:
    1. Explicit ``mcp_submit_result`` (legacy hook).
    2. ``leetcode_detail`` from ``submit_solution_async`` (real LeetCode path).
    3. Mock oracle when ``use_real_leetcode_submissions()`` is false.
    """
    if mcp_submit_result is not None:
        text = str(mcp_submit_result).lower()
        if "accept" in text or "accepted" in text:
            return True
        if "wrong" in text or "reject" in text or "error" in text:
            return False

    if leetcode_detail is not None:
        state = str(leetcode_detail.get("state", "")).upper()
        status_msg = str(leetcode_detail.get("status_msg", "")).lower()
        return state == "SUCCESS" or status_msg == "accepted"

    if use_real_leetcode_submissions():
        raise LeetCodeSubmitError(
            "Real LeetCode submit was expected but no verdict detail was provided. "
            "Ensure solve_from_leetcode uses submit_solution_async."
        )

    return mock_accepted(slug, code, lang)
