"""OpenAI-compatible HTTP server."""

from __future__ import annotations

import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from .router import Router, RouterError


class _RouterHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def create_server(host: str, port: int, router: Router, api_key: str | None = None) -> ThreadingHTTPServer:
    expected_key = api_key if api_key is not None else os.getenv("ROUTER_API_KEY")

    class Handler(BaseHTTPRequestHandler):
        server_version = "free-llm-router/0.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _write_json(self, status: int, payload: dict[str, Any], extra: dict[str, str] | None = None) -> None:
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if extra:
                for key, value in extra.items():
                    self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def _authorised(self) -> bool:
            if not expected_key:
                return True
            value = self.headers.get("Authorization", "")
            return value == f"Bearer {expected_key}"

        def _route(self) -> str:
            return urlsplit(self.path).path.rstrip("/") or "/"

        def do_GET(self) -> None:  # noqa: N802
            if not self._authorised():
                self._write_json(401, {"error": {"message": "unauthorized", "type": "authentication_error"}})
                return
            route = self._route()
            if route == "/health":
                self._write_json(200, router.health())
            elif route == "/v1/models":
                self._write_json(200, router.models())
            else:
                self._write_json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})

        def do_POST(self) -> None:  # noqa: N802
            if not self._authorised():
                self._write_json(401, {"error": {"message": "unauthorized", "type": "authentication_error"}})
                return
            if self._route() != "/v1/chat/completions":
                self._write_json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                response = router.execute(payload)
            except (ValueError, json.JSONDecodeError):
                self._write_json(400, {"error": {"message": "invalid JSON body", "type": "invalid_request_error"}})
                return
            except RouterError as exc:
                self._write_json(exc.status_code, {"error": {"message": str(exc), "type": "router_error"}}, {"X-Router-Attempts": str(exc.attempts)})
                return
            extra = {
                "X-Router-Provider": response.provider,
                "X-Router-Model": response.model,
                "X-Router-Attempts": str(response.attempts),
            }
            if response.stream is not None:
                self.send_response(response.status)
                self.send_header("Content-Type", response.headers.get("Content-Type", "text/event-stream"))
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                for key, value in extra.items():
                    self.send_header(key, value)
                self.end_headers()
                try:
                    while True:
                        chunk = response.stream.read(65536)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                finally:
                    response.stream.close()
                return
            self.send_response(response.status)
            self.send_header("Content-Type", response.headers.get("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(response.body or b"")))
            for key, value in extra.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(response.body or b"")

    return _RouterHTTPServer((host, port), Handler)


def serve(host: str = "127.0.0.1", port: int = 8787, router: Router | None = None) -> None:
    server = create_server(host, port, router or Router.from_environment())
    try:
        server.serve_forever()
    finally:
        server.server_close()
