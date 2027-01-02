#!/usr/bin/env python3
"""Offline HTTP security checks for server/wizza_server.py.

Guards against:
- Unauthenticated execution of POST /api/wizza/benchmark when api_key is set
- Non-constant-time API key comparison in _check_auth()
- Sibling-directory prefix bypass on /wizza-assets/ (e.g. web/ vs web-secret/)
- Unbounded or negative Content-Length and unbounded chunked bodies in _read_json()
"""
from __future__ import annotations

import json
import socket
import sys
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import wizza_server as server


def reply(messages, **kwargs):
    yield "content", "ok"
    yield "done", {"finish_reason": "stop"}


def _raw_http(address: tuple[str, int], payload: bytes, timeout: float = 1.5) -> tuple[int, bytes]:
    with socket.create_connection(address, timeout=timeout) as sock:
        sock.settimeout(timeout)
        sock.sendall(payload)
        chunks: list[bytes] = []
        try:
            while True:
                data = sock.recv(4096)
                if not data:
                    break
                chunks.append(data)
                joined = b"".join(chunks)
                if b"\r\n\r\n" in joined:
                    head, body = joined.split(b"\r\n\r\n", 1)
                    cl = None
                    for line in head.split(b"\r\n")[1:]:
                        if line.lower().startswith(b"content-length:"):
                            cl = int(line.split(b":", 1)[1].strip())
                            break
                    if cl is not None and len(body) >= cl:
                        break
        except socket.timeout:
            return 0, b"".join(chunks)
    raw = b"".join(chunks)
    if not raw or b"\r\n\r\n" not in raw:
        return 0, raw
    head, body = raw.split(b"\r\n\r\n", 1)
    status_line = head.split(b"\r\n", 1)[0].decode("ascii", "replace")
    parts = status_line.split()
    code = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
    return code, body


class ServerSecurityTests(unittest.TestCase):
    def setUp(self):
        self.httpd = server._WizzaHTTPServer(
            ("127.0.0.1", 0),
            server.WizzaHTTPHandler,
            SimpleNamespace(
                model="wizza/local-qwen",
                api_key="test-key",
                aliases=[],
                host="127.0.0.1",
                port=0,
                engine=SimpleNamespace(max_context=8192),
                generate_chat_stream=reply,
            ),
        )
        self.rt = self.httpd.rt
        self.address = self.httpd.server_address
        self.rt.port = self.address[1]
        self.addCleanup(self.httpd.server_close)
        threading.Thread(target=self.httpd.serve_forever, args=(0.05,), daemon=True).start()
        self.addCleanup(self.httpd.shutdown)

    def _request(self, method: str, path: str, body: bytes | None = None, headers: dict[str, str] | None = None):
        conn = HTTPConnection(*self.address, timeout=3)
        try:
            hdrs = dict(headers or {})
            conn.request(method, path, body=body, headers=hdrs)
            resp = conn.getresponse()
            data = resp.read()
            return resp.status, data
        finally:
            conn.close()

    def test_benchmark_requires_auth_and_forwards_api_key(self):
        mock_bench = MagicMock(return_value={
            "median_prose_tok_s": 1.0,
            "peak_tok_s": 1.0,
            "best_ttft_ms": 1.0,
            "arithmetic_391_verified": True,
        })
        with patch.object(server, "run_wizza_benchmark", mock_bench):
            status, _ = self._request("POST", "/api/wizza/benchmark", b"{}", {"Content-Type": "application/json"})
            self.assertEqual(status, 401, "unauthenticated benchmark must return 401")
            mock_bench.assert_not_called()

            status, _ = self._request(
                "POST",
                "/api/wizza/benchmark",
                b"{}",
                {"Content-Type": "application/json", "Authorization": "Bearer wrong"},
            )
            self.assertEqual(status, 401, "wrong API key on benchmark must return 401")
            mock_bench.assert_not_called()

            status, _ = self._request(
                "POST",
                "/api/wizza/benchmark",
                b'{"mode":"quick"}',
                {"Content-Type": "application/json", "Authorization": "Bearer test-key"},
            )
            self.assertEqual(status, 200)
            mock_bench.assert_called_once_with(
                f"http://127.0.0.1:{self.address[1]}",
                "wizza/local-qwen",
                mode="quick",
                api_key="test-key",
            )

            status, _ = self._request(
                "POST",
                "/api/wizza/benchmark",
                b'{"mode":"quick"}',
                {"Content-Type": "application/json", "X-API-Key": "test-key"},
            )
            self.assertEqual(status, 200)
            self.assertEqual(mock_bench.call_count, 2)

    def test_check_auth_uses_constant_time_compare(self):
        self.assertTrue(hasattr(server, "hmac"), "wizza_server must import hmac for constant-time auth comparison")
        real_compare = server.hmac.compare_digest
        calls: list[tuple[str, str]] = []

        def spy(a, b):
            calls.append((a, b))
            return real_compare(a, b)

        with patch.object(server.hmac, "compare_digest", side_effect=spy):
            self.assertEqual(
                self._request("GET", "/v1/models", headers={"Authorization": "Bearer test-key"})[0],
                200,
            )
            self.assertTrue(len(calls) >= 1)
            calls.clear()
            self.assertEqual(
                self._request("GET", "/v1/models", headers={"X-API-Key": "test-key"})[0],
                200,
            )
            self.assertTrue(len(calls) >= 1)
            calls.clear()
            self.assertEqual(
                self._request("GET", "/v1/models", headers={"Authorization": "Bearer nope"})[0],
                401,
            )
            self.assertTrue(len(calls) >= 1)

    def test_wizza_assets_blocks_sibling_prefix_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            web_dir = Path(tmp) / "web"
            sibling = Path(tmp) / "web-secret"
            web_dir.mkdir()
            sibling.mkdir()
            (web_dir / "ok.txt").write_bytes(b"ok")
            (sibling / "leak.txt").write_bytes(b"secret")
            with patch.object(server, "WEB_DIR", web_dir):
                status, data = self._request("GET", "/wizza-assets/ok.txt")
                self.assertEqual(status, 200)
                self.assertEqual(data, b"ok")

                raw = (
                    b"GET /wizza-assets/../web-secret/leak.txt HTTP/1.1\r\n"
                    b"Host: 127.0.0.1\r\n"
                    b"Connection: close\r\n\r\n"
                )
                code, body = _raw_http(self.address, raw)
                self.assertEqual(code, 404, f"sibling prefix traversal returned {code}: {body!r}")
                self.assertNotIn(b"secret", body)

    def test_content_length_bounds_and_invalid_values(self):
        self.assertTrue(hasattr(server, "MAX_JSON_BODY_BYTES"), "wizza_server must define MAX_JSON_BODY_BYTES")
        self.assertTrue(hasattr(server, "MAX_BENCH_BODY_BYTES"), "wizza_server must define MAX_BENCH_BODY_BYTES")
        auth = {"Content-Type": "application/json", "Authorization": "Bearer test-key"}
        small = json.dumps({"model": "wizza/local-qwen", "messages": [{"role": "user", "content": "hi"}]}).encode()
        oversized = json.dumps({"model": "wizza/local-qwen", "messages": [{"role": "user", "content": "x" * 200}]}).encode()
        with patch.object(server, "MAX_JSON_BODY_BYTES", 128), patch.object(server, "MAX_BENCH_BODY_BYTES", 32):
            status, _ = self._request("POST", "/v1/chat/completions", small, auth)
            self.assertEqual(status, 200)

            status, _ = self._request("POST", "/v1/chat/completions", oversized, auth)
            self.assertEqual(status, 413)

            huge_req = (
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Authorization: Bearer test-key\r\n"
                b"Content-Type: application/json\r\n"
                b"Content-Length: 999999999999\r\n"
                b"Connection: close\r\n\r\n"
            )
            code, _ = _raw_http(self.address, huge_req)
            self.assertEqual(code, 413)

            neg_req = (
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Authorization: Bearer test-key\r\n"
                b"Content-Type: application/json\r\n"
                b"Content-Length: -5\r\n"
                b"Connection: close\r\n\r\n"
            )
            code, _ = _raw_http(self.address, neg_req)
            self.assertEqual(code, 400)

            bench_big = json.dumps({"mode": "a" * 64}).encode()
            status, _ = self._request("POST", "/api/wizza/benchmark", bench_big, auth)
            self.assertEqual(status, 413)

    def test_chunked_body_enforces_size_limit(self):
        self.assertTrue(hasattr(server, "MAX_JSON_BODY_BYTES"), "wizza_server must define MAX_JSON_BODY_BYTES")
        small = json.dumps({"model": "wizza/local-qwen", "messages": [{"role": "user", "content": "hi"}]}).encode()
        chunked_ok = (
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Authorization: Bearer test-key\r\n"
            b"Content-Type: application/json\r\n"
            b"Transfer-Encoding: chunked\r\n"
            b"Connection: close\r\n\r\n"
            + f"{len(small):x}\r\n".encode("ascii")
            + small
            + b"\r\n0\r\n\r\n"
        )
        # Advertise a single 160-byte (0xa0) chunk without sending the payload:
        # bounded _read_json must reject with 413 before reading the body.
        chunked_big = (
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Authorization: Bearer test-key\r\n"
            b"Content-Type: application/json\r\n"
            b"Transfer-Encoding: chunked\r\n"
            b"Connection: close\r\n\r\n"
            b"a0\r\n"
        )
        with patch.object(server, "MAX_JSON_BODY_BYTES", 128):
            code, _ = _raw_http(self.address, chunked_ok)
            self.assertEqual(code, 200)

            code, _ = _raw_http(self.address, chunked_big)
            self.assertEqual(code, 413)


if __name__ == "__main__":
    unittest.main()
