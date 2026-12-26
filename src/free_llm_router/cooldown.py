"""Thread-safe tiered cooldown and circuit-breaker state."""

from __future__ import annotations

import email.utils
import json
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping


@dataclass(frozen=True)
class CooldownDecision:
    category: str
    duration: float
    unhealthy: bool = False


def _retry_after_seconds(value: str | None, now: float) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value.strip()))
    except ValueError:
        try:
            when = email.utils.parsedate_to_datetime(value)
            if when.tzinfo is None:
                when = when.replace(tzinfo=timezone.utc)
            return max(0.0, when.timestamp() - now)
        except (TypeError, ValueError, OverflowError):
            return None


def classify_http_error(
    status: int | None,
    headers: Mapping[str, str] | None = None,
    body: str = "",
    *,
    now: float | None = None,
    failure_streak: int = 0,
) -> CooldownDecision:
    """Classify an upstream failure into a safe retry cooldown."""

    now = time.time() if now is None else now
    headers = headers or {}
    lowered = body.lower()
    if status == 429:
        exact = _retry_after_seconds(headers.get("Retry-After") or headers.get("retry-after"), now)
        if exact is not None:
            return CooldownDecision("retry-after", exact)
        if any(token in lowered for token in ("daily", "per day", "rpd", "requests per day")):
            return CooldownDecision("daily", 8 * 60 * 60)
        if any(token in lowered for token in ("monthly", "insufficient_quota", "credit", "credits")):
            return CooldownDecision("monthly", 72 * 60 * 60)
        return CooldownDecision("burst", 60)
    if status == 402 or any(token in lowered for token in ("monthly", "insufficient_quota", "credit exhausted")):
        return CooldownDecision("monthly", 72 * 60 * 60)
    if status in (401, 403):
        return CooldownDecision("auth", 0, unhealthy=True)
    if status is not None and 500 <= status <= 599:
        return CooldownDecision("server", min(120, 30 * (2 ** min(failure_streak, 2))))
    return CooldownDecision("unknown", 30)


class CooldownTracker:
    """Persistable, thread-safe provider health state."""

    def __init__(
        self,
        state_path: str | Path | None = None,
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.state_path = Path(state_path).expanduser() if state_path else None
        self._clock = clock
        self._lock = threading.RLock()
        self._state: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.state_path or not self.state_path.exists():
            return
        try:
            loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                self._state = {str(k): dict(v) for k, v in loaded.items() if isinstance(v, dict)}
        except (OSError, ValueError, TypeError):
            self._state = {}

    def _save(self) -> None:
        if not self.state_path:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.state_path.with_suffix(self.state_path.suffix + ".tmp")
        temporary.write_text(json.dumps(self._state, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(self.state_path)

    def _entry(self, provider: str) -> dict[str, Any]:
        return self._state.setdefault(provider, {"cooldown_until": 0.0, "unhealthy": False, "failure_streak": 0})

    def is_healthy(self, provider: str) -> bool:
        with self._lock:
            entry = self._entry(provider)
            return not entry.get("unhealthy", False) and float(entry.get("cooldown_until", 0)) <= self._clock()

    def status(self, provider: str) -> dict[str, Any]:
        with self._lock:
            entry = dict(self._entry(provider))
            remaining = max(0.0, float(entry.get("cooldown_until", 0)) - self._clock())
            entry["cooldown_seconds"] = round(remaining, 3)
            entry["healthy"] = not entry.get("unhealthy", False) and remaining <= 0
            return entry

    def active_cooldowns(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {name: self.status(name) for name in self._state if self.status(name)["cooldown_seconds"] > 0}

    def mark_success(self, provider: str) -> None:
        with self._lock:
            entry = self._entry(provider)
            entry["failure_streak"] = 0
            entry["last_success"] = self._clock()
            self._save()

    def record_failure(
        self,
        provider: str,
        status: int | None = None,
        *,
        headers: Mapping[str, str] | None = None,
        body: str = "",
        timeout: bool = False,
    ) -> CooldownDecision:
        with self._lock:
            entry = self._entry(provider)
            streak = int(entry.get("failure_streak", 0))
            if timeout:
                decision = CooldownDecision("timeout", min(120, 30 * (2 ** min(streak, 2))))
            else:
                decision = classify_http_error(status, headers, body, now=self._clock(), failure_streak=streak)
            entry["failure_streak"] = streak + 1 if decision.category in ("server", "timeout") else 0
            entry["last_reason"] = decision.category
            if decision.unhealthy:
                entry["unhealthy"] = True
            if decision.duration > 0:
                entry["cooldown_until"] = self._clock() + decision.duration
            self._save()
            return decision

    def clear(self, provider: str) -> None:
        with self._lock:
            self._state.pop(provider, None)
            self._save()
