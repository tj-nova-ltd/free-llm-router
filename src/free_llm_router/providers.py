"""Provider catalog and environment/configuration discovery.

The built-in catalog intentionally contains public endpoint metadata only. API
keys are read at runtime from environment variables or a user-owned JSON file.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class ProviderConfig:
    """Configuration for one OpenAI-compatible upstream."""

    name: str
    base_url: str
    api_key_env: str | None = None
    models: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    api_key: str | None = None
    headers: Mapping[str, str] = field(default_factory=dict)

    @property
    def armed(self) -> bool:
        return bool(self.api_key or (self.api_key_env and os.getenv(self.api_key_env)))

    def resolved_api_key(self) -> str | None:
        return self.api_key or (os.getenv(self.api_key_env) if self.api_key_env else None)

    def models_for(self, tier: str) -> tuple[str, ...]:
        return tuple(self.models.get(tier, ()))


def _provider(
    name: str,
    base_url: str,
    env: str,
    *,
    fast: tuple[str, ...] = (),
    reason: tuple[str, ...] = (),
    code: tuple[str, ...] = (),
    vision: tuple[str, ...] = (),
) -> ProviderConfig:
    return ProviderConfig(
        name=name,
        base_url=base_url.rstrip("/"),
        api_key_env=env,
        models={"fast": fast, "reason": reason, "code": code, "vision": vision},
    )


# Public API-compatible endpoints and commonly available free-tier model IDs.
# Catalog entries are metadata, not guarantees of provider availability; users
# can replace or extend them with FREE_LLM_ROUTER_CONFIG.
BUILTIN_CATALOG: tuple[ProviderConfig, ...] = (
    _provider(
        "nvidia",
        "https://integrate.api.nvidia.com/v1",
        "NVIDIA_API_KEY",
        fast=("meta/llama-3.1-8b-instruct",),
        reason=("meta/llama-3.1-70b-instruct",),
        code=("qwen/qwen2.5-coder-32b-instruct",),
        vision=("microsoft/phi-3.5-vision-instruct",),
    ),
    _provider(
        "groq",
        "https://api.groq.com/openai/v1",
        "GROQ_API_KEY",
        fast=("llama-3.1-8b-instant",),
        reason=("llama-3.3-70b-versatile",),
        code=("qwen/qwen3-32b",),
        vision=("meta-llama/llama-4-scout-17b-16e-instruct",),
    ),
    _provider(
        "openrouter",
        "https://openrouter.ai/api/v1",
        "OPENROUTER_API_KEY",
        fast=("meta-llama/llama-3.2-3b-instruct:free",),
        reason=("deepseek/deepseek-r1:free",),
        code=("qwen/qwen3-coder:free",),
        vision=("google/gemma-3-27b-it:free",),
    ),
    _provider(
        "gemini",
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "GEMINI_API_KEY",
        fast=("gemini-2.0-flash",),
        reason=("gemini-2.5-flash",),
        code=("gemini-2.5-flash",),
        vision=("gemini-2.0-flash",),
    ),
    _provider(
        "cohere",
        "https://api.cohere.com/compatibility/v1",
        "COHERE_API_KEY",
        fast=("command-r7b-12-2024",),
        reason=("command-a-03-2025",),
        code=("command-a-03-2025",),
    ),
    _provider(
        "cerebras",
        "https://api.cerebras.ai/v1",
        "CEREBRAS_API_KEY",
        fast=("llama-3.1-8b",),
        reason=("llama-3.3-70b",),
        code=("qwen-3-32b",),
    ),
)


class ProviderConfigError(ValueError):
    """Raised when a custom provider configuration is invalid."""


def _normalise_models(value: Any) -> dict[str, tuple[str, ...]]:
    if not isinstance(value, Mapping):
        raise ProviderConfigError("provider models must be an object keyed by tier")
    result: dict[str, tuple[str, ...]] = {}
    for tier, models in value.items():
        if isinstance(models, str):
            models = [models]
        if not isinstance(models, list) or not all(isinstance(model, str) for model in models):
            raise ProviderConfigError(f"models for tier {tier!r} must be a string list")
        result[str(tier)] = tuple(models)
    return result


def _from_json_entry(entry: Mapping[str, Any]) -> ProviderConfig:
    try:
        name = str(entry["name"]).strip()
        base_url = str(entry["base_url"]).strip().rstrip("/")
    except KeyError as exc:
        raise ProviderConfigError(f"custom provider is missing {exc.args[0]!r}") from exc
    if not name or not base_url:
        raise ProviderConfigError("custom provider name and base_url cannot be empty")
    env = entry.get("api_key_env")
    api_key = entry.get("api_key")
    if env is not None and not isinstance(env, str):
        raise ProviderConfigError("api_key_env must be a string")
    if api_key is not None and not isinstance(api_key, str):
        raise ProviderConfigError("api_key must be a string")
    headers = entry.get("headers", {})
    if not isinstance(headers, Mapping) or not all(isinstance(k, str) and isinstance(v, str) for k, v in headers.items()):
        raise ProviderConfigError("headers must be a string-to-string object")
    return ProviderConfig(
        name=name,
        base_url=base_url,
        api_key_env=env or f"{name.upper().replace('-', '_')}_API_KEY",
        api_key=api_key,
        models=_normalise_models(entry.get("models", {})),
        headers=dict(headers),
    )


def load_custom_providers(path: str | os.PathLike[str] | None = None) -> list[ProviderConfig]:
    """Load custom providers from a JSON file, if configured."""

    selected = path or os.getenv("FREE_LLM_ROUTER_CONFIG")
    if not selected:
        return []
    config_path = Path(selected).expanduser()
    with config_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    entries = data.get("providers") if isinstance(data, Mapping) else data
    if not isinstance(entries, list):
        raise ProviderConfigError("config must contain a providers list")
    return [_from_json_entry(entry) for entry in entries if isinstance(entry, Mapping)]


def discover_providers(
    *,
    config_path: str | os.PathLike[str] | None = None,
    environ: Mapping[str, str] | None = None,
) -> list[ProviderConfig]:
    """Return built-ins plus custom providers, preserving catalog order.

    The router can operate with one armed provider; inactive providers remain
    visible to ``models`` and ``health`` so configuration is easy to inspect.
    """

    source = environ if environ is not None else os.environ
    providers = [
        replace(provider, api_key=source.get(provider.api_key_env)) if environ is not None else provider
        for provider in BUILTIN_CATALOG
    ]
    custom = load_custom_providers(config_path)
    if environ is not None:
        custom = [replace(provider, api_key=source.get(provider.api_key_env)) if not provider.api_key else provider for provider in custom]
    return [*providers, *custom]


def all_tiers() -> tuple[str, ...]:
    return ("auto", "fast", "reason", "code", "vision")
