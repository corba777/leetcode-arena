"""Fake ToolContext for unit-testing arena tools without ADK runtime."""

from __future__ import annotations

from typing import Any


class FakeToolContext:
    """Minimal stand-in for ``google.adk.tools.tool_context.ToolContext``."""

    def __init__(self, *, agent_name: str, state: dict[str, Any]) -> None:
        self.agent_name = agent_name
        self.state = state
