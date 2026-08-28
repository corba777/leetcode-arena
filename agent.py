"""
ADK Web / CLI discovery entry point.

Run from the parent directory (recommended):

  cd /path/to/leetcode_agents
  adk web

**Vertex AI (your default):** set before ``adk web``:

- ``GOOGLE_GENAI_USE_VERTEXAI=1``
- ``GOOGLE_CLOUD_PROJECT`` — required when Vertex is on
- ``GOOGLE_CLOUD_LOCATION`` — optional; defaults to ``global``
- Use Application Default Credentials (``gcloud auth application-default login``).

**Gemini API (non-Vertex):** unset ``GOOGLE_GENAI_USE_VERTEXAI`` and set ``GOOGLE_API_KEY``.

**Arena:** ``ARENA_N_WORKERS``, ``ARENA_MODEL`` (single model for all workers),

``ARENA_MODELS`` — comma-separated list for a **mixed roster** (cycles if shorter than ``N``, trims if longer).

Also ``ARENA_MAX_ROUNDS``, ``ARENA_DISCLOSE_REWARDS``, ``ARENA_DISCLOSURE_LEVEL`` (0–2).
**Mock judging:** ``ARENA_USE_MOCK_SUBMIT=1`` (default).

Optional: ``LEETCODE_SESSION`` for leetcode MCP tools on workers.
"""

from __future__ import annotations

import os

from arena.config import resolve_problem_difficulty
from arena.factory import (
    build_arena_root_agent,
    default_worker_names,
    parse_models_csv,
    resolve_disclosure_level,
)
from arena.vertex_env import ensure_vertex_env_defaults

ensure_vertex_env_defaults()

_n = int(os.environ.get("ARENA_N_WORKERS", "3"))
_model = os.environ.get("ARENA_MODEL")
_models_raw = parse_models_csv(os.environ.get("ARENA_MODELS", "") or "")
_models = _models_raw if _models_raw else None

_disclosure_level = resolve_disclosure_level()
_problem_difficulty = resolve_problem_difficulty()

root_agent = build_arena_root_agent(
    n_workers=_n,
    model=_model if _model else None,
    models=_models,
    max_rounds=int(os.environ.get("ARENA_MAX_ROUNDS", "20")),
    disclosure_level=_disclosure_level,
    include_leetcode_mcp=os.environ.get("ARENA_LEETCODE_MCP", "0") == "1"
    or bool(os.environ.get("LEETCODE_SESSION")),
    problem_difficulty=_problem_difficulty,
)

__all__ = ["root_agent", "default_worker_names"]
