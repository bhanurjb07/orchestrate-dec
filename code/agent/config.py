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


@dataclass(frozen=True)
class Config:
    """LLM runtime settings. The API key is excluded from repr so it never reaches logs."""
    api_key: str | None = field(default=None, repr=False)
    agent_model: str = "gemini-3.7-flash"
    media_model: str = "gemini-3.5-flash-lite"
    rpm: int = 10
    max_retries: int = 4
    timeout_s: float = 120.0
    budget_usd: float = 5.0
    workers: int = 4
    agent_thinking_level: str | None = "low"  # minimal / low / medium / high; "" or "default" = model default
    cache_path: Path = CODE_DIR / "cache" / "llm_calls.jsonl"
    offline: bool = False

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None, env_file: Path | None = ENV_FILE) -> "Config":
        """Build from environment variables (loading env_file first when reading os.environ)."""
        if env is None:
            if env_file is not None:
                load_env_file(env_file)
            env = dict(os.environ)
        get = lambda name, default: env.get(name) or default  # noqa: E731
        cache = Path(get("LLM_CACHE", "cache/llm_calls.jsonl"))
        return cls(
            api_key=env.get("GEMINI_API_KEY") or None,
            agent_model=get("AGENT_MODEL", cls.agent_model),
            media_model=get("MEDIA_MODEL", cls.media_model),
            rpm=int(get("LLM_RPM", cls.rpm)),
            max_retries=int(get("LLM_MAX_RETRIES", cls.max_retries)),
            timeout_s=float(get("LLM_TIMEOUT_S", cls.timeout_s)),
            budget_usd=float(get("LLM_BUDGET_USD", cls.budget_usd)),
            workers=int(get("LLM_WORKERS", cls.workers)),
            agent_thinking_level=_thinking_level(get("AGENT_THINKING_LEVEL", cls.agent_thinking_level)),
            cache_path=cache if cache.is_absolute() else CODE_DIR / cache,
            offline=get("LLM_OFFLINE", "0").strip().lower() in ("1", "true", "yes"),
        )
