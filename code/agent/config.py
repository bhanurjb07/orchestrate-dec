"""Runtime configuration read from environment variables (and code/.env when present)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
ENV_FILE = CODE_DIR / ".env"
PRICES_FILE = CODE_DIR / "config" / "prices.json"


def parse_env_file(text: str) -> dict[str, str]:
    """Parse KEY=VALUE lines; ignore blanks, comments and malformed lines; strip matching quotes."""
    values: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def load_env_file(path: Path = ENV_FILE) -> None:
    """Copy .env values into os.environ without overriding variables already set."""
    if path.is_file():
        for key, value in parse_env_file(path.read_text(encoding="utf-8")).items():
            os.environ.setdefault(key, value)


THINKING_LEVELS = ("minimal", "low", "medium", "high")


def _thinking_level(value: str | None) -> str | None:
    """A Gemini thinking level, or None to leave the model default."""
    level = (value or "").strip().lower()
    if level in ("", "default", "none"):
        return None
    if level not in THINKING_LEVELS:
        raise ValueError(f"AGENT_THINKING_LEVEL must be one of {THINKING_LEVELS} or 'default', not {value!r}")
    return level


PROVIDERS = ("anthropic", "gemini")
DEFAULT_MODELS = {"anthropic": ("claude-haiku-5-5", "claude-haiku-5-5"),
                  "gemini": ("gemini-3.7-flash", "gemini-3.5-flash-lite")}


@dataclass(frozen=True)
class Config:
    """LLM runtime settings. API keys are excluded from repr so they never reach logs.

    provider picks the LLM provider (LLM_PROVIDER). api_key is the Gemini key (GEMINI_API_KEY);
    anthropic_api_key is ANTHROPIC_API_KEY. agent_thinking_level is Gemini's thinking level;
    agent_thinking_budget is Anthropic's extended-thinking budget (0 = off).
    """
    api_key: str | None = field(default=None, repr=False)
    anthropic_api_key: str | None = field(default=None, repr=False)
    provider: str = "anthropic"
    agent_model: str = DEFAULT_MODELS["anthropic"][0]
    media_model: str = DEFAULT_MODELS["anthropic"][1]
    rpm: int = 10
    max_retries: int = 4
    timeout_s: float = 120.0
    budget_usd: float = 5.0
    workers: int = 4
    agent_thinking_level: str | None = "low"  # Gemini: minimal / low / medium / high; "default" = model default
    agent_thinking_budget: int = 0            # Anthropic: extended-thinking tokens; 0 = off
    agent_max_prompt_tokens: int = 90_000     # prompt-size guard per agent turn
    circuit_cooldown_s: float = 60.0          # open-circuit cool-down before one trial call
    cache_path: Path = CODE_DIR / "cache" / "llm_calls.jsonl"
    offline: bool = False

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None, env_file: Path | None = ENV_FILE) -> "Config":
        """Build from environment variables (loading env_file first when reading os.environ).

        AGENT_MODEL / MEDIA_MODEL override the provider's defaults; for Gemini the defaults come from
        GEMINI_AGENT_MODEL / GEMINI_MEDIA_MODEL when set."""
        if env is None:
            if env_file is not None:
                load_env_file(env_file)
            env = dict(os.environ)
        get = lambda name, default: env.get(name) or default  # noqa: E731
        provider = get("LLM_PROVIDER", cls.provider).strip().lower()
        if provider not in PROVIDERS:
            raise ValueError(f"LLM_PROVIDER must be one of {PROVIDERS}, not {provider!r}")
        agent_default, media_default = DEFAULT_MODELS[provider]
        if provider == "gemini":
            agent_default = get("GEMINI_AGENT_MODEL", agent_default)
            media_default = get("GEMINI_MEDIA_MODEL", media_default)
        cache = Path(get("LLM_CACHE", "cache/llm_calls.jsonl"))
        return cls(
            api_key=env.get("GEMINI_API_KEY") or None,
            anthropic_api_key=env.get("ANTHROPIC_API_KEY") or None,
            provider=provider,
            agent_model=get("AGENT_MODEL", agent_default),
            media_model=get("MEDIA_MODEL", media_default),
            rpm=int(get("LLM_RPM", cls.rpm)),
            max_retries=int(get("LLM_MAX_RETRIES", cls.max_retries)),
            timeout_s=float(get("LLM_TIMEOUT_S", cls.timeout_s)),
            budget_usd=float(get("LLM_BUDGET_USD", cls.budget_usd)),
            workers=int(get("LLM_WORKERS", cls.workers)),
            agent_thinking_level=_thinking_level(get("AGENT_THINKING_LEVEL", cls.agent_thinking_level)),
            agent_thinking_budget=int(get("AGENT_THINKING_BUDGET", cls.agent_thinking_budget)),
            agent_max_prompt_tokens=int(get("AGENT_MAX_PROMPT_TOKENS", cls.agent_max_prompt_tokens)),
            circuit_cooldown_s=float(get("LLM_CIRCUIT_COOLDOWN_S", cls.circuit_cooldown_s)),
            cache_path=cache if cache.is_absolute() else CODE_DIR / cache,
            offline=get("LLM_OFFLINE", "0").strip().lower() in ("1", "true", "yes"),
        )
