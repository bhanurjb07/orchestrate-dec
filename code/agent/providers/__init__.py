"""LLM providers behind the neutral interface in agent/llm.py.

make_client(config) builds the provider named by LLM_PROVIDER. The SDK of a provider is imported
only when that provider is used, so the other SDK does not need to be installed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agent.config import Config
from agent.llm import RUNS_DIR, LLMClient

PROVIDERS = ("anthropic", "gemini")


def make_client(config: Config, run_id: str | None = None, runs_dir: Path = RUNS_DIR, **kwargs: Any) -> LLMClient:
    """The configured provider's client."""
    if config.provider == "anthropic":
        from agent.providers.anthropic_provider import AnthropicClient
        return AnthropicClient(config, run_id=run_id, runs_dir=runs_dir, **kwargs)
    if config.provider == "gemini":
        from agent.providers.gemini import GeminiClient
        return GeminiClient(config, run_id=run_id, runs_dir=runs_dir, **kwargs)
    raise ValueError(f"LLM_PROVIDER must be one of {PROVIDERS}, not {config.provider!r}")
