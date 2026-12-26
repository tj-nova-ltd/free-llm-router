from __future__ import annotations

import io
import json
import os
import pathlib
import sys
import threading
import time
import unittest
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from free_llm_router.cli import main
from free_llm_router.cooldown import CooldownTracker, classify_http_error
from free_llm_router.providers import ProviderConfig
from free_llm_router.router import Router
from free_llm_router.server import create_server


class MockUpstreamHandler(BaseHTTPRequestHandler):
    mode = "success"
    calls = 0

    def log_message(self, *_args):
        return

    def do_GET(self):  # noqa: N802
        body = json.dumps({"object": "list", "data": []}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):  # noqa: N802
        type(self).calls += 1
        _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        if type(self).mode == "429" and type(self).calls == 1:
            body = b'{"error":{"message":"burst rate limit"}}'
            self.send_response(429)
            self.send_header("Retry-After", "0.1")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if type(self).mode == "daily":
            body = b'{"error":{"message":"daily RPD exhausted"}}'
            self.send_response(429)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        body = json.dumps({"id": "mock", "choices": [{"message": {"role": "assistant", "content": "pong"}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class RouterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.upstream = ThreadingHTTPServer(("127.0.0.1", 0), MockUpstreamHandler)
        cls.upstream_thread = threading.Thread(target=cls.upstream.serve_forever, daemon=True)
        cls.upstream_thread.start()
        cls.base_url = f"http://127.0.0.1:{cls.upstream.server_port}/v1"

    @classmethod
    def tearDownClass(cls):
        cls.upstream.shutdown()
        cls.upstream.server_close()

    def setUp(self):
        MockUpstreamHandler.mode = "success"
        MockUpstreamHandler.calls = 0
        self.provider = ProviderConfig("mock", self.base_url, models={"fast": ("mock-fast",), "reason": ("mock-reason",)}, api_key="test-secret")

    def test_normal_chat_completion_routing(self):
        result = Router([self.provider], timeout=2).execute({"model": "fast", "messages": [{"role": "user", "content": "ping"}]})
        self.assertEqual(result.provider, "mock")
        self.assertEqual(result.model, "mock-fast")
        self.assertEqual(json.loads(result.body)["choices"][0]["message"]["content"], "pong")

    def test_failover_after_retry_after(self):
        MockUpstreamHandler.mode = "429"
        secondary = ProviderConfig("secondary", self.base_url, models={"fast": ("secondary-fast",)}, api_key="another-secret")
        result = Router([self.provider, secondary], timeout=2).execute({"model": "fast", "messages": []})
        self.assertEqual(result.provider, "secondary")
        self.assertEqual(result.attempts, 2)
        self.assertGreaterEqual(Router([self.provider]).cooldown.status("mock")["cooldown_seconds"], 0)

    def test_daily_and_monthly_cooldown_classification(self):
        daily = classify_http_error(429, {}, "daily RPD exhausted", now=100)
        monthly = classify_http_error(402, {}, "credit exhausted", now=100)
        self.assertEqual(daily.category, "daily")
        self.assertEqual(daily.duration, 8 * 60 * 60)
        self.assertEqual(monthly.category, "monthly")
        self.assertEqual(monthly.duration, 72 * 60 * 60)
        now = [100.0]
        tracker = CooldownTracker(clock=lambda: now[0])
        tracker.record_failure("mock", 429, body="daily RPD")
        self.assertFalse(tracker.is_healthy("mock"))
        now[0] += 8 * 60 * 60 + 1
        self.assertTrue(tracker.is_healthy("mock"))

    def test_health_never_exposes_secret_keys(self):
        router = Router([self.provider])
        server = create_server("127.0.0.1", 0, router)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/health") as response:
                body = response.read().decode()
            self.assertNotIn("test-secret", body)
            self.assertIn("mock", body)
        finally:
            server.shutdown()
            server.server_close()

    def test_models_schema(self):
        payload = Router([self.provider]).models()
        self.assertEqual(payload["object"], "list")
        ids = {item["id"] for item in payload["data"]}
        self.assertTrue({"auto", "fast", "reason", "code", "vision"}.issubset(ids))
        self.assertIn("mock/mock-fast", ids)

    def test_http_server_chat_headers_and_models(self):
        server = create_server("127.0.0.1", 0, Router([self.provider]))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            request = urllib.request.Request(
                f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                data=json.dumps({"model": "fast", "messages": [{"role": "user", "content": "ping"}]}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request) as response:
                self.assertEqual(response.headers["X-Router-Provider"], "mock")
                self.assertEqual(response.headers["X-Router-Model"], "mock-fast")
                self.assertEqual(response.headers["X-Router-Attempts"], "1")
            with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/v1/models") as response:
                self.assertEqual(response.headers["Content-Type"], "application/json")
                self.assertEqual(json.loads(response.read())["object"], "list")
        finally:
            server.shutdown()
            server.server_close()

    def test_cli_models_and_serve_smoke(self):
        old = os.environ.get("GROQ_API_KEY")
        os.environ["GROQ_API_KEY"] = "cli-secret"
        try:
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(main(["models"]), 0)
            self.assertIn("groq: armed", output.getvalue())
            self.assertNotIn("cli-secret", output.getvalue())
        finally:
            if old is None:
                os.environ.pop("GROQ_API_KEY", None)
            else:
                os.environ["GROQ_API_KEY"] = old

        server = create_server("127.0.0.1", 0, Router([self.provider]))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/health") as response:
                self.assertEqual(response.status, 200)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
