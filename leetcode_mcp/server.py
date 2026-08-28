"""Stdio MCP server exposing arena-relevant LeetCode tools."""

from __future__ import annotations

import json
import os
from typing import Any

from mcp.server.fastmcp import FastMCP

from .client import LeetCodeClient, LeetCodeApiError

mcp = FastMCP("leetcode-arena-mcp")


def _client() -> LeetCodeClient:
    return LeetCodeClient.from_env()


def _json_text(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False)


@mcp.tool()
async def get_problem(titleSlug: str) -> str:
    """Retrieve details for a LeetCode problem by URL slug."""
    try:
        return _json_text(await _client().get_problem(titleSlug))
    except LeetCodeApiError as exc:
        return _json_text({"error": str(exc)})


@mcp.tool()
async def search_problems(
    category: str = "all-code-essentials",
    tags: list[str] | None = None,
    difficulty: str | None = None,
    searchKeywords: str | None = None,
    limit: int = 10,
    offset: int = 0,
) -> str:
    """Search LeetCode problems with optional filters."""
    try:
        result = await _client().search_problems(
            category=category,
            tags=tags,
            difficulty=difficulty,
            search_keywords=searchKeywords,
            limit=limit,
            offset=offset,
        )
        return _json_text(result)
    except LeetCodeApiError as exc:
        return _json_text({"error": str(exc)})


@mcp.tool()
async def get_daily_challenge() -> str:
    """Return today's daily challenge problem."""
    try:
        return _json_text(await _client().get_daily_challenge())
    except LeetCodeApiError as exc:
        return _json_text({"error": str(exc)})


@mcp.tool()
async def pick_random_problem(
    category: str = "all-code-essentials",
    tags: list[str] | None = None,
    difficulty: str | None = None,
    excludeSlugs: list[str] | None = None,
) -> str:
    """Pick one random LeetCode problem (optional difficulty/tags filters)."""
    try:
        result = await _client().pick_random_problem(
            category=category,
            tags=tags,
            difficulty=difficulty,
            exclude_slugs=set(excludeSlugs or []),
        )
        return _json_text(result)
    except LeetCodeApiError as exc:
        return _json_text({"error": str(exc)})


@mcp.tool()
async def submit_solution(
    titleSlug: str,
    lang: str,
    typedCode: str,
    timeoutMs: int = 120_000,
    pollIntervalMs: int = 1500,
) -> str:
    """Submit code and poll until the judge finishes (requires LEETCODE_SESSION)."""
    try:
        result = await _client().submit_solution(
            titleSlug,
            lang,
            typedCode,
            timeout_ms=timeoutMs,
            poll_ms=pollIntervalMs,
        )
        return _json_text(result)
    except LeetCodeApiError as exc:
        return _json_text({"error": str(exc), "message": str(exc)})


def run_stdio() -> None:
    # FastMCP reads env; session is expected via LEETCODE_SESSION.
    if not os.environ.get("LEETCODE_SESSION", "").strip():
        # Browse tools work without auth; submit will fail with a clear message.
        pass
    mcp.run(transport="stdio")
