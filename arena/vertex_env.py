"""Vertex AI configuration for ADK / ``google.genai`` (see Google ADK docs).

Environment (typical):

- ``GOOGLE_GENAI_USE_VERTEXAI=1`` — route Generative AI calls through Vertex AI.
- ``GOOGLE_CLOUD_PROJECT`` — GCP project id (no default — must be set for Vertex).
- ``GOOGLE_CLOUD_LOCATION`` — region (**defaults** to ``global`` if unset).

Authentication: Application Default Credentials (``gcloud auth application-default login``)
or workload identity in GCE/GKE/Cloud Run.

Submission oracle for the arena stays **mock** unless you unset ``ARENA_USE_MOCK_SUBMIT``.
"""

from __future__ import annotations

import os

HARDCODED_GOOGLE_CLOUD_PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT", "")
HARDCODED_GOOGLE_CLOUD_LOCATION = "global"
ADC_VERIFY_TIMEOUT_SEC = 30


def is_vertex_enabled() -> bool:
    v = os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").strip().lower()
    return v in ("1", "true", "yes", "on")


def ensure_vertex_env_defaults() -> None:
    """Populate ``GOOGLE_CLOUD_PROJECT`` / ``GOOGLE_CLOUD_LOCATION`` when Vertex is on.

    Existing env values (e.g. in CI or local overrides) win via ``setdefault``.
    """
    if not is_vertex_enabled():
        return
    os.environ.setdefault("GOOGLE_CLOUD_PROJECT", HARDCODED_GOOGLE_CLOUD_PROJECT)
    os.environ.setdefault("GOOGLE_CLOUD_LOCATION", HARDCODED_GOOGLE_CLOUD_LOCATION)


def vertex_env_missing() -> list[str]:
    """Return env var names that are required for Vertex but still unset after defaults."""
    if not is_vertex_enabled():
        return []
    ensure_vertex_env_defaults()
    missing = []
    for var in ("GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION"):
        if not os.environ.get(var, "").strip():
            missing.append(var)
    return missing


def assert_vertex_env() -> None:
    """Raise ``RuntimeError`` if Vertex is enabled but required env is incomplete."""
    ensure_vertex_env_defaults()
    miss = vertex_env_missing()
    if miss:
        raise RuntimeError(
            "Vertex AI is enabled (GOOGLE_GENAI_USE_VERTEXAI) but missing: "
            + ", ".join(miss)
        )


def assert_genai_auth_configured() -> None:
    """Fail fast when no LLM credentials are configured."""
    if is_vertex_enabled():
        return
    if os.environ.get("GOOGLE_API_KEY", "").strip():
        return
    if os.environ.get("OPENAI_API_KEY", "").strip():
        return
    if os.environ.get("ANTHROPIC_API_KEY", "").strip():
        return
    # Ollama needs no key — just a reachable endpoint
    if os.environ.get("OLLAMA_BASE_URL", "").strip() or os.environ.get("OLLAMA_URL", "").strip():
        return
    raise RuntimeError(
        "No LLM credentials configured for ADK.\n"
        "Options:\n"
        "  Vertex AI:  export GOOGLE_GENAI_USE_VERTEXAI=1 && gcloud auth application-default login\n"
        "  Gemini API: export GOOGLE_API_KEY=your_key\n"
        "  OpenAI:     export OPENAI_API_KEY=your_key\n"
        "  Ollama:     export OLLAMA_BASE_URL=http://localhost:11434/v1\n"
    )


def verify_vertex_adc(*, timeout_sec: int | None = None) -> None:
    """Refresh Application Default Credentials before a long arena run.

    Fails fast with an actionable message when ``oauth2.googleapis.com`` is
    unreachable or ADC is missing — instead of timing out mid-match on a worker.
    """
    if not is_vertex_enabled():
        return
    ensure_vertex_env_defaults()
    timeout = timeout_sec if timeout_sec is not None else ADC_VERIFY_TIMEOUT_SEC
    try:
        import google.auth
        import google.auth.transport.requests
        from google.auth.exceptions import DefaultCredentialsError, TransportError
    except ImportError as exc:
        raise RuntimeError(
            "Vertex is enabled but google-auth is not installed."
        ) from exc

    try:
        creds, _project = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
    except DefaultCredentialsError as exc:
        raise RuntimeError(
            "Vertex AI requires Application Default Credentials.\n"
            "Run: gcloud auth application-default login\n"
            "Or set GOOGLE_APPLICATION_CREDENTIALS to a service-account key."
        ) from exc

    request = google.auth.transport.requests.Request()
    try:
        if not creds.valid:
            creds.refresh(request)
    except TransportError as exc:
        raise RuntimeError(
            "Could not refresh Google OAuth token (oauth2.googleapis.com timed out).\n"
            "This is usually network/VPN/firewall — not an arena bug.\n"
            "Try:\n"
            "  gcloud auth application-default login\n"
            "  curl -I https://oauth2.googleapis.com\n"
            "  reduce --workers (fewer parallel Vertex calls)\n"
            f"Original error: {exc}"
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            "ADC refresh failed before arena start. "
            "Run: gcloud auth application-default login\n"
            f"Original error: {type(exc).__name__}: {exc}"
        ) from exc


def default_arena_model() -> str:
    """Model id for ``LlmAgent``; overridable via ``ARENA_MODEL``."""
    return os.environ.get("ARENA_MODEL", "gemini-3.5-flash-lite")
