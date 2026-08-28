#!/usr/bin/env python3
"""Smoke-test the in-repo LeetCode MCP server (stdio) and Python client.

Usage:
  python scripts/test_leetcode_mcp.py
  python scripts/test_leetcode_mcp.py --submit   # also test auth + submit (needs LEETCODE_SESSION)

No manual server start — this script spawns ``python -m leetcode_mcp`` like ADK does.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# Repo root on sys.path when run as ``python scripts/test_leetcode_mcp.py``.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from arena.leetcode_client import (  # noqa: E402
    leetcode_session_configured,
    mcp_stdio_server_params,
    parse_submission_payload,
)
from leetcode_mcp.client import LeetCodeClient  # noqa: E402


def _tool_text(result) -> dict:
    if result.isError:
        block = result.content[0] if result.content else None
        text = getattr(block, "text", str(block)) if block else "unknown error"
        raise RuntimeError(text)
    block = result.content[0]
    text = getattr(block, "text", str(block))
    return json.loads(text)


async def test_direct_client() -> None:
    print("== direct client (no MCP) ==")
    client = LeetCodeClient.from_env()
    daily = await client.get_daily_challenge()
    slug = (daily.get("question") or {}).get("titleSlug")
    print(f"  get_daily_challenge: slug={slug!r}")

    problem = await client.get_problem("two-sum")
    print(f"  get_problem(two-sum): id={problem.get('questionId')!r} difficulty={problem.get('difficulty')!r}")

    search = await client.search_problems(difficulty="EASY", limit=3)
    slugs = [q.get("titleSlug") for q in search.get("questions", [])]
    print(f"  search_problems(EASY, limit=3): {slugs}")

    rnd = await client.pick_random_problem(difficulty="EASY")
    print(f"  pick_random_problem(EASY): slug={rnd.get('titleSlug')!r}")


async def test_mcp_stdio() -> None:
    print("== MCP stdio server ==")
    params = mcp_stdio_server_params()
    print(f"  spawn: {params.command} {' '.join(params.args)}")

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            names = sorted(t.name for t in tools.tools)
            print(f"  list_tools: {names}")
            expected = {
                "get_daily_challenge",
                "get_problem",
                "pick_random_problem",
                "search_problems",
                "submit_solution",
            }
            missing = expected - set(names)
            if missing:
                raise RuntimeError(f"missing tools: {sorted(missing)}")

            daily = _tool_text(await session.call_tool("get_daily_challenge", {}))
            slug = (daily.get("question") or {}).get("titleSlug")
            print(f"  tool get_daily_challenge: slug={slug!r}")

            prob = _tool_text(await session.call_tool("get_problem", {"titleSlug": "two-sum"}))
            print(f"  tool get_problem: id={prob.get('questionId')!r}")

            search = _tool_text(
                await session.call_tool(
                    "search_problems",
                    {"difficulty": "EASY", "limit": 2},
                )
            )
            print(f"  tool search_problems: total={search.get('total')}")


async def test_submit_optional() -> None:
    if not leetcode_session_configured():
        print("== submit (skipped: LEETCODE_SESSION not set) ==")
        return
    print("== submit (auth) via direct client ==")
    from leetcode_mcp.client import LeetCodeApiError, LeetCodeClient

    bad_code = "class Solution:\n    def twoSum(self, nums, target):\n        return []\n"
    try:
        payload = await LeetCodeClient.from_env().submit_solution(
            "two-sum",
            "python3",
            bad_code,
            timeout_ms=60_000,
            poll_ms=1500,
        )
    except LeetCodeApiError as exc:
        print(f"  FAILED: {exc}")
        raise SystemExit(1) from exc
    accepted, detail = parse_submission_payload(payload)
    print(f"  submit two-sum (intentional WA): accepted={accepted} status={detail.get('status_msg')!r}")


async def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test leetcode_mcp")
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Also run authenticated submit test (needs LEETCODE_SESSION).",
    )
    args = parser.parse_args()

    await test_direct_client()
    await test_mcp_stdio()
    if args.submit:
        await test_submit_optional()
    print("\nOK — LeetCode MCP smoke test passed.")


if __name__ == "__main__":
    asyncio.run(main())
