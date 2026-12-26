"""Core failover router using Python's standard-library HTTP client."""

from __future__ import annotations

import json
import os
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, BinaryIO, Iterable

from .cooldown import CooldownTracker
from .providers import ProviderConfig, discover_providers


@dataclass
class RouterResponse:
    status: int
    headers: dict[str, str]
    provider: str
    model: str
    attempts: int
    body: bytes | None = None
    stream: BinaryIO | None = None


class RouterError(RuntimeError):
    def __init__(self, message: str, *, status_code: int = 503, attempts: int = 0) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.attempts = attempts


class Router:
    """Select a virtual tier and fail over across healthy armed providers."""

    def __init__(
        self,
        providers: Iterable[ProviderConfig] | None = None,
        *,
        cooldown: CooldownTracker | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.providers = list(providers) if providers is not None else discover_providers()
        self.cooldown = cooldown or CooldownTracker(os.getenv("FREE_LLM_ROUTER_STATE_FILE"))
        self.timeout = timeout

    @classmethod
    def from_environment(cls, **kwargs: Any) -> "Router":
        return cls(discover_providers(), **kwargs)

    @staticmethod
    def _has_image(payload: dict[str, Any]) -> bool:
        for message in payload.get("messages", []):
            content = message.get("content") if isinstance(message, dict) else None
            if isinstance(content, list) and any(isinstance(item, dict) and item.get("type") in {"image_url", "input_image"} for item in content):
                return True
        return False

    def _candidate_pairs(self, requested: str, payload: dict[str, Any]) -> list[tuple[ProviderConfig, str]]:
        requested = requested or "auto"
        if "/" in requested and requested.split("/", 1)[0] in {p.name for p in self.providers}:
            provider_name, model = requested.split("/", 1)
            return [(p, model) for p in self.providers if p.name == provider_name and p.armed]
        if requested not in {"auto", "fast", "reason", "code", "vision"}:
            pairs = [(p, requested) for p in self.providers if p.armed and any(requested in models for models in p.models.values())]
            if pairs:
                return pairs
        tier = requested
        if tier == "auto":
            tier = "vision" if self._has_image(payload) else "fast"
        tiers = [tier] + [other for other in ("fast", "reason", "code", "vision") if other != tier]
        pairs: list[tuple[ProviderConfig, str]] = []
        seen: set[tuple[str, str]] = set()
        for current_tier in tiers:
            for provider in self.providers:
                if not provider.armed:
                    continue
                for model in provider.models_for(current_tier):
                    pair = (provider.name, model)
                    if pair not in seen:
                        pairs.append((provider, model))
                        seen.add(pair)
        return pairs

    def _open(self, provider: ProviderConfig, model: str, payload: dict[str, Any]) -> RouterResponse:
        body_payload = dict(payload)
        body_payload["model"] = model
        body = json.dumps(body_payload, separators=(",", ":")).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "text/event-stream" if payload.get("stream") else "application/json"}
        headers.update(provider.headers)
        api_key = provider.resolved_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        request = urllib.request.Request(f"{provider.base_url}/chat/completions", data=body, headers=headers, method="POST")
        try:
            response = urllib.request.urlopen(request, timeout=self.timeout)
        except urllib.error.HTTPError as exc:
            error_body = exc.read(4096).decode("utf-8", errors="replace")
            self.cooldown.record_failure(provider.name, exc.code, headers=dict(exc.headers.items()), body=error_body)
            raise
        except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
            self.cooldown.record_failure(provider.name, timeout=True, body=str(exc))
            raise
        response_headers = {key: value for key, value in response.headers.items()}
        if payload.get("stream"):
            self.cooldown.mark_success(provider.name)
            return RouterResponse(200, response_headers, provider.name, model, 0, stream=response)
        try:
            response_body = response.read()
        finally:
            response.close()
        self.cooldown.mark_success(provider.name)
        return RouterResponse(response.status, response_headers, provider.name, model, 0, body=response_body)

    def execute(self, payload: dict[str, Any]) -> RouterResponse:
        if not isinstance(payload, dict):
            raise RouterError("request body must be a JSON object", status_code=400)
        requested = str(payload.get("model") or "auto")
        candidates = self._candidate_pairs(requested, payload)
        candidates = [(provider, model) for provider, model in candidates if self.cooldown.is_healthy(provider.name)]
        if not candidates:
            raise RouterError("no armed and healthy provider matches the requested tier", status_code=503)
        last_error: str | None = None
        last_status = 503
        attempted = 0
        for provider, model in candidates:
            if not self.cooldown.is_healthy(provider.name):
                continue
            attempted += 1
            try:
                response = self._open(provider, model, payload)
                response.attempts = attempted
                return response
            except urllib.error.HTTPError as exc:
                last_status = exc.code
                last_error = f"upstream {provider.name} returned HTTP {exc.code}"
                continue
            except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
                last_error = f"upstream {provider.name} failed: {type(exc).__name__}"
                continue
        raise RouterError(last_error or "all providers failed", status_code=last_status, attempts=attempted)

    def health(self) -> dict[str, Any]:
        records = []
        for provider in self.providers:
            state = self.cooldown.status(provider.name)
            records.append({
                "name": provider.name,
                "armed": provider.armed,
                "healthy": bool(provider.armed and state["healthy"]),
                "cooldown_seconds": state["cooldown_seconds"],
                "cooldown_reason": state.get("last_reason"),
            })
        return {
            "status": "ok" if any(record["healthy"] for record in records) else "degraded",
            "providers": records,
            "configured_count": len(records),
            "armed_count": sum(record["armed"] for record in records),
            "healthy_count": sum(record["healthy"] for record in records),
            "active_cooldowns": self.cooldown.active_cooldowns(),
        }

    def models(self) -> dict[str, Any]:
        data = [{"id": tier, "object": "model", "owned_by": "free-llm-router", "type": "virtual"} for tier in ("auto", "fast", "reason", "code", "vision")]
        for provider in self.providers:
            if provider.armed:
                for tier, models in provider.models.items():
                    for model in models:
                        data.append({"id": f"{provider.name}/{model}", "object": "model", "owned_by": provider.name, "type": "upstream", "tier": tier})
        return {"object": "list", "data": data}
