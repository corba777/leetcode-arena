"""LeetCode submit client — native Python API by default, optional external MCP.

Default path calls ``leetcode_mcp.client`` directly (no Node/npx subprocess).
Set ``LEETCODE_MCP_BACKEND=npx`` to use ``@jinzcdev/leetcode-mcp-server`` instead.
Requires ``LEETCODE_SESSION`` and ``ARENA_USE_MOCK_SUBMIT`` unset / ``0``.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

try:
    from mcp.shared.exceptions import McpError
except ImportError:
    from mcp.shared.exceptions import MCPError as McpError

# Serialize real submits — LeetCode rate-limits aggressively.
_submit_lock = asyncio.Lock()
_last_submit_ts = 0.0

_LANG_ALIASES = {
    "python": "python3",
    "py": "python3",
    "python3": "python3",
    "cpp": "cpp",
    "c++": "cpp",
    "java": "java",
    "javascript": "javascript",
    "js": "javascript",
    "typescript": "typescript",
    "ts": "typescript",
    "go": "go",
    "golang": "go",
    "rust": "rust",
    "csharp": "csharp",
    "c#": "csharp",
    "kotlin": "kotlin",
    "swift": "swift",
    "ruby": "ruby",
    "scala": "scala",
}


class LeetCodeSubmitError(RuntimeError):
    """Raised when MCP / LeetCode returns an error payload."""


def leetcode_session_configured() -> bool:
    return bool(os.environ.get("LEETCODE_SESSION", "").strip())


def use_real_leetcode_submissions() -> bool:
    """True when arena scoring should call LeetCode instead of the mock oracle."""
    mock = os.environ.get("ARENA_USE_MOCK_SUBMIT", "").strip().lower()
    if mock in ("1", "true", "yes", "on"):
        return False
    return leetcode_session_configured()


def use_python_leetcode_backend() -> bool:
    backend = os.environ.get("LEETCODE_MCP_BACKEND", "python").strip().lower()
    return backend not in ("npx", "node", "external")


def normalize_lang(lang: str) -> str:
    key = (lang or "python3").strip().lower().replace("_", "-")
    return _LANG_ALIASES.get(key, lang.strip())


def _mcp_server_params() -> StdioServerParameters:
    if not leetcode_session_configured():
        raise LeetCodeSubmitError(
            "LEETCODE_SESSION is not set — export your LeetCode session cookie first."
        )
    package = os.environ.get(
        "LEETCODE_MCP_PACKAGE",
        "github:jinzcdev/leetcode-mcp-server",
    )
    site = os.environ.get("LEETCODE_SITE", "global")
    session = os.environ["LEETCODE_SESSION"]
    return StdioServerParameters(
        command="npx",
        args=["-y", package, "--site", site, "--session", session],
    )


def mcp_stdio_server_params() -> StdioServerParameters:
    """Stdio params for the LeetCode MCP server used by ADK worker toolsets."""
    if use_python_leetcode_backend():
        site = os.environ.get("LEETCODE_SITE", "global")
        session = os.environ.get("LEETCODE_SESSION", "")
        args = ["-m", "leetcode_mcp", "--site", site]
        if session:
            args.extend(["--session", session])
        return StdioServerParameters(command=sys.executable, args=args)
    return _mcp_server_params()


def _tool_result_to_dict(result: Any) -> dict[str, Any]:
    if result.isError:
        text = ""
        if result.content:
            block = result.content[0]
            text = getattr(block, "text", str(block))
        raise LeetCodeSubmitError(text or "MCP tool returned isError=True")
    if not result.content:
        return {}
    block = result.content[0]
    text = getattr(block, "text", None)
    if not text:
        return {"raw": str(block)}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"raw": text}


def parse_submission_payload(payload: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Interpret submit JSON into accepted bool + detail dict."""
    if payload.get("error"):
        raise LeetCodeSubmitError(
            f"{payload.get('error')}: {payload.get('message', payload)}"
        )
    check = payload.get("check") or {}
    if not isinstance(check, dict):
        check = {}
    state = str(check.get("state", "")).upper()
    status_msg = str(check.get("status_msg") or check.get("status") or state or "unknown")
    accepted = state == "SUCCESS" or status_msg.strip().lower() == "accepted"
    detail = {
        "source": "leetcode",
        "state": state or None,
        "status_msg": status_msg,
        "title_slug": payload.get("titleSlug"),
        "question_id": payload.get("questionId"),
        "check_url": payload.get("checkUrl"),
    }
    return accepted, detail


def _format_submit_error(exc: BaseException) -> str:
    """Flatten ExceptionGroup / nested MCP failures into one message."""
    nested = getattr(exc, "exceptions", None)
    if nested:
        return "; ".join(_format_submit_error(e) for e in nested)
    return f"{type(exc).__name__}: {exc}"


async def _call_submit_tool_mcp(
    slug: str,
    code: str,
    norm_lang: str,
    *,
    timeout_ms: int,
    poll_ms: int,
    question_id: str | None = None,
) -> dict[str, Any]:
    del question_id  # MCP submit resolves questionId from titleSlug
    async with stdio_client(_mcp_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(
                "submit_solution",
                {
                    "titleSlug": slug,
                    "lang": norm_lang,
                    "typedCode": code,
                    "timeoutMs": timeout_ms,
                    "pollIntervalMs": poll_ms,
                },
            )
            return _tool_result_to_dict(result)


async def _call_submit_python(
    slug: str,
    code: str,
    norm_lang: str,
    *,
    timeout_ms: int,
    poll_ms: int,
    question_id: str | None = None,
) -> dict[str, Any]:
    from leetcode_mcp.client import LeetCodeApiError, get_shared_client

    try:
        return await get_shared_client().submit_solution(
            slug,
            norm_lang,
            code,
            question_id=question_id,
            timeout_ms=timeout_ms,
            poll_ms=poll_ms,
        )
    except LeetCodeApiError as exc:
        raise LeetCodeSubmitError(str(exc)) from exc


async def submit_solution_async(
    slug: str,
    code: str,
    lang: str,
    *,
    question_id: str | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Submit to LeetCode; returns (accepted, detail)."""
    global _last_submit_ts
    timeout_ms = int(os.environ.get("LEETCODE_SUBMIT_TIMEOUT_MS", "120000"))
    poll_ms = int(os.environ.get("LEETCODE_SUBMIT_POLL_MS", "1500"))
    norm_lang = normalize_lang(lang)
    min_gap = float(os.environ.get("ARENA_LEETCODE_MIN_SUBMIT_SEC", "5"))
    max_retries = max(1, int(os.environ.get("ARENA_LEETCODE_SUBMIT_RETRIES", "3")))
    submit_fn = _call_submit_python if use_python_leetcode_backend() else _call_submit_tool_mcp

    last_err: BaseException | None = None
    for attempt in range(max_retries):
        try:
            async with _submit_lock:
                if min_gap > 0:
                    wait = min_gap - (time.monotonic() - _last_submit_ts)
                    if wait > 0:
                        await asyncio.sleep(wait)
                payload = await submit_fn(
                    slug,
                    code,
                    norm_lang,
                    timeout_ms=timeout_ms,
                    poll_ms=poll_ms,
                    question_id=question_id,
                )
                _last_submit_ts = time.monotonic()
            return parse_submission_payload(payload)
        except (LeetCodeSubmitError, McpError, OSError, asyncio.TimeoutError) as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                await asyncio.sleep(min(2.0 * (attempt + 1), 6.0))
                continue
            raise LeetCodeSubmitError(_format_submit_error(exc)) from exc
        except BaseException as exc:
            if getattr(exc, "exceptions", None):
                last_err = exc
                if attempt + 1 < max_retries:
                    await asyncio.sleep(min(2.0 * (attempt + 1), 6.0))
                    continue
                raise LeetCodeSubmitError(_format_submit_error(exc)) from exc
            raise
    raise LeetCodeSubmitError(_format_submit_error(last_err or RuntimeError("submit failed")))


def mcp_toolset_package_args() -> list[str]:
    """Legacy npx args (only when ``LEETCODE_MCP_BACKEND=npx``)."""
    package = os.environ.get(
        "LEETCODE_MCP_PACKAGE",
        "github:jinzcdev/leetcode-mcp-server",
    )
    site = os.environ.get("LEETCODE_SITE", "global")
    session = os.environ.get("LEETCODE_SESSION", "")
    args = ["-y", package, "--site", site]
    if session:
        args.extend(["--session", session])
    return args
