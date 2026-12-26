"""Command-line interface for free-llm-router."""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from . import __version__
from .providers import BUILTIN_CATALOG, discover_providers
from .router import Router, RouterError
from .server import serve


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="free-llm-router", description="One OpenAI-compatible endpoint for free-tier LLM APIs.")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    serve_parser = sub.add_parser("serve", help="start the local OpenAI-compatible server")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8787)
    doctor = sub.add_parser("doctor", help="probe configured providers concurrently")
    doctor.add_argument("--timeout", type=float, default=10)
    doctor.add_argument("--json", action="store_true")
    ask = sub.add_parser("ask", help="send one prompt through the router")
    ask.add_argument("prompt")
    ask.add_argument("--tier", choices=("fast", "reason", "code", "vision"), default="fast")
    ask.add_argument("--image")
    sub.add_parser("models", help="show the catalog and armed providers")
    return parser


def _models() -> int:
    armed = {provider.name for provider in discover_providers() if provider.armed}
    print("Built-in providers:")
    for provider in BUILTIN_CATALOG:
        state = "armed" if provider.name in armed else "not armed"
        print(f"- {provider.name}: {state}")
        for tier, models in provider.models.items():
            if models:
                print(f"  {tier}: {', '.join(models)}")
    custom = [provider for provider in discover_providers() if provider not in BUILTIN_CATALOG]
    if custom:
        print("Custom providers:")
        for provider in custom:
            print(f"- {provider.name}: {'armed' if provider.armed else 'not armed'}")
    return 0


def _probe(provider: Any, timeout: float) -> dict[str, Any]:
    started = time.perf_counter()
    request = urllib.request.Request(f"{provider.base_url}/models", headers={"Authorization": f"Bearer {provider.resolved_api_key()}"} if provider.resolved_api_key() else {})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = response.status
            response.read(128)
        ok = 200 <= status < 500
    except urllib.error.HTTPError as exc:
        status = exc.code
        ok = 200 <= status < 500
    except Exception as exc:  # pragma: no cover - platform/network specific
        status = None
        ok = False
        error = type(exc).__name__
    else:
        error = None
    result = {"provider": provider.name, "status": status, "ok": ok, "latency_ms": round((time.perf_counter() - started) * 1000, 1)}
    if error:
        result["error"] = error
    return result


def _doctor(timeout: float, as_json: bool) -> int:
    providers = [provider for provider in discover_providers() if provider.armed]
    with ThreadPoolExecutor(max_workers=max(1, len(providers))) as pool:
        futures = [pool.submit(_probe, provider, timeout) for provider in providers]
        results = [future.result() for future in as_completed(futures)]
    results.sort(key=lambda item: item["latency_ms"])
    if as_json:
        print(json.dumps({"providers": results}, indent=2))
    else:
        if not results:
            print("No armed providers found. Set one of the supported *_API_KEY variables.")
        for item in results:
            state = "ok" if item["ok"] else "failed"
            print(f"{item['provider']:<12} {state:<6} {item['latency_ms']:>8.1f} ms" + (f" HTTP {item['status']}" if item["status"] else f" {item['error']}"))
    return 0 if all(item["ok"] for item in results) else 1


def _ask(prompt: str, tier: str, image_path: str | None) -> int:
    content: Any = prompt
    if image_path:
        mime = mimetypes.guess_type(image_path)[0] or "application/octet-stream"
        with open(image_path, "rb") as handle:
            encoded = base64.b64encode(handle.read()).decode("ascii")
        content = [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}}]
    try:
        response = Router.from_environment().execute({"model": tier, "messages": [{"role": "user", "content": content}]})
    except RouterError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if response.stream:
        while chunk := response.stream.read(65536):
            sys.stdout.buffer.write(chunk)
        response.stream.close()
        return 0
    data = json.loads(response.body or b"{}")
    choices = data.get("choices", [])
    if choices:
        message = choices[0].get("message", {})
        print(message.get("content", ""))
    else:
        print(json.dumps(data, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "serve":
        serve(args.host, args.port)
        return 0
    if args.command == "models":
        return _models()
    if args.command == "doctor":
        return _doctor(args.timeout, args.json)
    if args.command == "ask":
        return _ask(args.prompt, args.tier, args.image)
    return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
