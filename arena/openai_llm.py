"""OpenAI-compatible and direct-Anthropic BaseLlm wrappers for ADK (no LiteLLM).

Supports:
  - OpenAI proper (``OPENAI_API_KEY``)
  - Ollama (``OLLAMA_URL`` / ``OLLAMA_BASE_URL``, default ``http://localhost:11434``)
  - Anthropic direct API (``ANTHROPIC_API_KEY``) — use ``anthropic/claude-*`` model ids

Register once at startup via ``LLMRegistry.register(...)``; see factory.py.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import AsyncGenerator
from typing import Any

from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

logger = logging.getLogger(__name__)

try:
    from typing import override  # 3.12+
except ImportError:
    from typing_extensions import override

try:
    import openai as _openai_mod
    from openai import AsyncOpenAI
except ImportError:
    _openai_mod = None  # type: ignore[assignment]
    AsyncOpenAI = None  # type: ignore[assignment, misc]


def _require_openai() -> None:
    if _openai_mod is None:
        raise ImportError("openai package required: pip install openai")


# ---------------------------------------------------------------------------
# genai ↔ OpenAI conversion helpers
# ---------------------------------------------------------------------------

def _contents_to_messages(
    contents: list[types.Content],
    system_instruction: str | None,
) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = []
    if system_instruction:
        msgs.append({"role": "system", "content": system_instruction})
    for content in contents or []:
        role = "assistant" if content.role == "model" else "user"
        for part in content.parts or []:
            if part.text:
                msgs.append({"role": role, "content": part.text})
            elif part.function_call:
                fc = part.function_call
                msgs.append({
                    "role": "assistant",
                    "tool_calls": [{
                        "id": fc.id or f"call_{fc.name}",
                        "type": "function",
                        "function": {
                            "name": fc.name,
                            "arguments": json.dumps(dict(fc.args or {})),
                        },
                    }],
                })
            elif part.function_response:
                fr = part.function_response
                msgs.append({
                    "role": "tool",
                    "tool_call_id": fr.id or f"call_{fr.name}",
                    "content": json.dumps(fr.response, default=str),
                })
    return msgs


def _function_declarations_to_tools(
    config: types.GenerateContentConfig | None,
) -> list[dict[str, Any]] | None:
    if not config or not config.tools:
        return None
    decls = config.tools[0].function_declarations
    if not decls:
        return None
    tools = []
    for d in decls:
        schema = d.parameters_json_schema or {}
        if not schema and d.parameters:
            schema = d.parameters.model_dump(exclude_none=True) if hasattr(d.parameters, "model_dump") else dict(d.parameters)
        tools.append({
            "type": "function",
            "function": {
                "name": d.name,
                "description": d.description or "",
                "parameters": schema,
            },
        })
    return tools or None


def _openai_response_to_llm_response(choice: Any, usage: Any) -> LlmResponse:
    msg = choice.message
    parts: list[types.Part] = []

    if msg.content:
        parts.append(types.Part(text=msg.content))

    for tc in msg.tool_calls or []:
        try:
            args = json.loads(tc.function.arguments)
        except (json.JSONDecodeError, TypeError):
            args = {"raw": tc.function.arguments}
        parts.append(types.Part(
            function_call=types.FunctionCall(
                id=tc.id,
                name=tc.function.name,
                args=args,
            )
        ))

    usage_meta = None
    if usage:
        usage_meta = types.GenerateContentResponseUsageMetadata(
            prompt_token_count=getattr(usage, "prompt_tokens", 0),
            candidates_token_count=getattr(usage, "completion_tokens", 0),
            total_token_count=getattr(usage, "total_tokens", 0),
        )

    return LlmResponse(
        content=types.Content(role="model", parts=parts),
        usage_metadata=usage_meta,
    )


# ---------------------------------------------------------------------------
# OpenAI wrapper
# ---------------------------------------------------------------------------

class OpenAILlm(BaseLlm):
    """ADK wrapper for OpenAI API (gpt-4o, o3, etc.)."""

    model: str = "gpt-5.4-nano"

    @classmethod
    @override
    def supported_models(cls) -> list[str]:
        return [r"gpt-.*", r"o[1-9].*", r"chatgpt-.*"]

    def _client(self) -> AsyncOpenAI:
        _require_openai()
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY must be set to use OpenAI models.")
        return AsyncOpenAI(api_key=api_key)

    @override
    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        _require_openai()
        model_name = llm_request.model or self.model
        system_instruction = (
            llm_request.config.system_instruction if llm_request.config else None
        )
        messages = _contents_to_messages(llm_request.contents, system_instruction)
        tools = _function_declarations_to_tools(llm_request.config)

        kwargs: dict[str, Any] = {"model": model_name, "messages": messages}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        client = self._client()
        try:
            response = await client.chat.completions.create(**kwargs)
        finally:
            await client.close()

        if response.choices:
            yield _openai_response_to_llm_response(response.choices[0], response.usage)
        else:
            yield LlmResponse(
                error_message="No choices returned from OpenAI",
            )


# ---------------------------------------------------------------------------
# Ollama wrapper (OpenAI-compatible local endpoint)
# ---------------------------------------------------------------------------

class OllamaLlm(BaseLlm):
    """ADK wrapper for Ollama local models via OpenAI-compatible API."""

    model: str = "llama3.1"

    @classmethod
    @override
    def supported_models(cls) -> list[str]:
        return [
            r"llama.*", r"mistral.*", r"mixtral.*", r"codellama.*",
            r"deepseek.*", r"qwen.*", r"phi.*", r"gemma.*local",
            r"ollama/.*",
        ]

    def _client(self) -> AsyncOpenAI:
        _require_openai()
        base_url = os.environ.get("OLLAMA_BASE_URL") or os.environ.get("OLLAMA_URL")
        if base_url and not base_url.endswith("/v1"):
            base_url = base_url.rstrip("/") + "/v1"
        base_url = base_url or "http://localhost:11434/v1"
        return AsyncOpenAI(base_url=base_url, api_key="ollama")

    @override
    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        _require_openai()
        model_name = llm_request.model or self.model
        if model_name.startswith("ollama/"):
            model_name = model_name[len("ollama/"):]
        system_instruction = (
            llm_request.config.system_instruction if llm_request.config else None
        )
        messages = _contents_to_messages(llm_request.contents, system_instruction)
        tools = _function_declarations_to_tools(llm_request.config)

        kwargs: dict[str, Any] = {"model": model_name, "messages": messages}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        client = self._client()
        try:
            response = await client.chat.completions.create(**kwargs)
        finally:
            await client.close()

        if response.choices:
            yield _openai_response_to_llm_response(response.choices[0], response.usage)
        else:
            yield LlmResponse(
                error_message="No choices returned from Ollama",
            )


# ---------------------------------------------------------------------------
# Direct Anthropic wrapper (ANTHROPIC_API_KEY, not Vertex)
# ---------------------------------------------------------------------------

class AnthropicDirectLlm(BaseLlm):
    """ADK wrapper for Anthropic direct API. Use ``anthropic/claude-*`` model ids."""

    model: str = "anthropic/claude-sonnet-5"

    @classmethod
    @override
    def supported_models(cls) -> list[str]:
        return [r"anthropic/.*"]

    @override
    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        try:
            from anthropic import AsyncAnthropic
        except ImportError as exc:
            raise ImportError("anthropic package required: pip install anthropic") from exc

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY must be set for anthropic/* models.")

        model_name = (llm_request.model or self.model)
        if model_name.startswith("anthropic/"):
            model_name = model_name[len("anthropic/"):]

        system_instruction = (
            llm_request.config.system_instruction if llm_request.config else None
        ) or ""

        # Convert genai Contents to Anthropic messages
        messages: list[dict[str, Any]] = []
        for content in llm_request.contents or []:
            role = "assistant" if content.role == "model" else "user"
            for part in content.parts or []:
                if part.text:
                    messages.append({"role": role, "content": part.text})
                elif part.function_call:
                    fc = part.function_call
                    messages.append({
                        "role": "assistant",
                        "content": [{
                            "type": "tool_use",
                            "id": fc.id or f"toolu_{fc.name}",
                            "name": fc.name,
                            "input": dict(fc.args or {}),
                        }],
                    })
                elif part.function_response:
                    fr = part.function_response
                    messages.append({
                        "role": "user",
                        "content": [{
                            "type": "tool_result",
                            "tool_use_id": fr.id or f"toolu_{fr.name}",
                            "content": json.dumps(fr.response, default=str),
                        }],
                    })

        # Build tools list
        tools = None
        if (
            llm_request.config
            and llm_request.config.tools
            and llm_request.config.tools[0].function_declarations
        ):
            tools = []
            for d in llm_request.config.tools[0].function_declarations:
                schema = d.parameters_json_schema or {}
                if not schema and d.parameters:
                    schema = d.parameters.model_dump(exclude_none=True) if hasattr(d.parameters, "model_dump") else dict(d.parameters)
                tools.append({
                    "name": d.name,
                    "description": d.description or "",
                    "input_schema": schema,
                })

        client = AsyncAnthropic(api_key=api_key)
        try:
            kwargs: dict[str, Any] = {
                "model": model_name,
                "max_tokens": 8192,
                "system": system_instruction,
                "messages": messages,
            }
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = {"type": "auto"}
            message = await client.messages.create(**kwargs)
        finally:
            await client.close()

        # Convert response
        parts: list[types.Part] = []
        for block in message.content:
            if getattr(block, "text", None):
                parts.append(types.Part(text=block.text))
            elif getattr(block, "type", None) == "tool_use":
                parts.append(types.Part(
                    function_call=types.FunctionCall(
                        id=block.id,
                        name=block.name,
                        args=block.input if isinstance(block.input, dict) else {},
                    )
                ))

        usage_meta = types.GenerateContentResponseUsageMetadata(
            prompt_token_count=message.usage.input_tokens,
            candidates_token_count=message.usage.output_tokens,
            total_token_count=message.usage.input_tokens + message.usage.output_tokens,
        )

        yield LlmResponse(
            content=types.Content(role="model", parts=parts),
            usage_metadata=usage_meta,
        )
