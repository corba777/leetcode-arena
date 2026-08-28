"""Cross-round worker memory (§7.7) for ``single_turn`` workflow nodes.

ADK forces ``include_contents='none'`` on single_turn nodes, so prior tool outcomes
are injected via ``before_model_callback`` from ``agent_history`` in session state.
"""

from __future__ import annotations

from typing import Any, Optional

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse

from .config import K_WORKER_MEMORY
from .state import K_AGENT_HISTORY


def format_agent_history_block(history: list[dict[str, Any]], *, limit: int = 24) -> str:
    if not history:
        return ""
    lines = ["Your prior actions this match (session memory):"]
    for entry in history[-limit:]:
        rnd = entry.get("round", "?")
        action = entry.get("action", "?")
        delta = entry.get("reward_delta", 0)
        meta = entry.get("meta") or {}
        slug = meta.get("slug")
        verdict = meta.get("verdict")
        bits = [f"round {rnd}", action, f"Δ{delta:+d}"]
        if slug:
            bits.append(f"slug={slug}")
        if verdict:
            bits.append(str(verdict))
        lines.append("- " + ", ".join(bits))
    return "\n".join(lines)


def inject_worker_history_callback(
    callback_context: CallbackContext,
    llm_request: LlmRequest,
) -> Optional[LlmResponse]:
    """Prepend compact action history to the system instruction when memory is enabled."""
    state = callback_context.state
    if not state.get(K_WORKER_MEMORY, True):
        return None

    agent = callback_context.agent_name
    hist_map = state.get(K_AGENT_HISTORY, {})
    history = list(hist_map.get(agent, []))
    block = format_agent_history_block(history)
    if not block:
        return None

    existing = llm_request.config.system_instruction
    if not existing:
        llm_request.config.system_instruction = block
    elif isinstance(existing, str):
        llm_request.config.system_instruction = f"{block}\n\n{existing}"
    else:
        llm_request.config.system_instruction = [block, *list(existing)]
    return None
