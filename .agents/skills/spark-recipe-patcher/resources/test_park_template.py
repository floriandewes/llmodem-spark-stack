#!/usr/bin/env python3
"""Integration test template for Spark recipe park/unpark + peer-parking + /v1/metrics.

Runnable directly against resources/park_manager.py to verify the drop-in supervisor,
or adapt the HTTP handler import to test your recipe's actual HTTP frontend.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import park_manager  # noqa: E402


FAKE_ENGINE_CODE = r"""
import json, os, signal, socket, sys
sock_path = sys.argv[1]
try:
    os.unlink(sock_path)
except OSError:
    pass
srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
srv.bind(sock_path)
srv.listen(16)
srv.settimeout(0.2)
stopping = False
def _stop(_s, _f):
    global stopping
    stopping = True
signal.signal(signal.SIGTERM, _stop)
signal.signal(signal.SIGINT, _stop)
while not stopping:
    try:
        conn, _ = srv.accept()
    except socket.timeout:
        continue
    except OSError:
        break
    data = b""
    while b"\n" not in data:
        c = conn.recv(4096)
        if not c:
            break
        data += c
    req = json.loads(data.split(b"\n", 1)[0].decode())
    if req.get("health"):
        resp = {"status": "ok", "active_sessions": 0, "pending_requests": 0}
        conn.sendall((json.dumps(resp) + "\n").encode())
    else:
        conn.sendall((json.dumps({"ok": True, "reply": "OK"}) + "\n").encode())
    conn.close()
srv.close()
try:
    os.unlink(sock_path)
except OSError:
    pass
"""


def _make_reference_handler(park_client: park_manager.ParkClient):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def _send(self, code: int, body: bytes, content_type: str = "application/json", extra_headers=None):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                st = park_client.status()
                self._send(200, json.dumps({"status": "parked" if st["parked"] else "ok", **st}).encode())
                return
            if self.path in ("/v1/metrics", "/metrics"):
                st = park_client.status()
                body = park_manager.format_park_metrics(st["resident_mask"], st["parked"]).encode()
                self._send(200, body, content_type="text/plain; version=0.0.4; charset=utf-8")
                return
            if self.path == "/admin/resident":
                if not park_manager.check_park_auth(self.headers.get("Authorization")):
                    self._send(401, json.dumps({"error": "unauthorized"}).encode())
                    return
                self._send(200, json.dumps(park_client.status()).encode())
                return
            self._send(404, b'{"error":"not found"}')

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode() or "{}")

            if self.path in ("/admin/park", "/admin/unpark"):
                if not park_manager.check_park_auth(self.headers.get("Authorization")):
                    self._send(401, json.dumps({"error": "unauthorized"}).encode())
                    return
                res = park_client.park(payload.get("holder")) if self.path.endswith("/park") else park_client.unpark(payload.get("holder"))
                extra = {"Retry-After": res["retry_after"]} if "retry_after" in res else None
                self._send(res["code"], json.dumps(res["body"]).encode(), extra_headers=extra)
                return

            if self.path == "/v1/chat/completions":
                acq = park_client.acquire()
                if acq["code"] != 200:
                    self._send(acq["code"], json.dumps(acq["body"]).encode())
                    return
                try:
                    self._send(200, json.dumps({"choices": [{"message": {"content": "OK"}}]}).encode())
                finally:
                    park_client.release()
                return

            self._send(404, b'{"error":"not found"}')

    return Handler


class TestSparkParkContract(unittest.TestCase):
    def _http(self, port: int, path: str, *, method: str = "GET", token: str | None = None, payload=None):
        headers = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        data = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def test_park_contract_roundtrip(self) -> None:
        peer_calls: list[tuple[str, str]] = []

        class PeerHandler(BaseHTTPRequestHandler):
            def log_message(self, *_a):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length).decode()
                peer_calls.append((self.headers.get("Authorization", ""), body))
                out = json.dumps({"ok": True, "mask": 0, "resident_mask": 0, "parked": True}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        peer_srv = HTTPServer(("127.0.0.1", 0), PeerHandler)
        peer_port = peer_srv.server_address[1]
        threading.Thread(target=peer_srv.serve_forever, daemon=True).start()

        keys = ("TF_PARK_TOKEN", "TF_PARK_PEERS", "TF_PARK_BOOT", "TF_PARK_AUTO")
        old_env = {k: os.environ.get(k) for k in keys}
        try:
            os.environ["TF_PARK_TOKEN"] = "test_secret_token"
            os.environ["TF_PARK_PEERS"] = f"http://127.0.0.1:{peer_port}"
            os.environ["TF_PARK_BOOT"] = "1"
            os.environ["TF_PARK_AUTO"] = "1"

            with tempfile.TemporaryDirectory() as td:
                engine_py = Path(td) / "fake_engine.py"
                engine_py.write_text(FAKE_ENGINE_CODE, encoding="utf-8")
                sock = str(Path(td) / "eng.sock")
                ctrl = str(Path(td) / "eng.sock.park")

                sup = park_manager.ParkSupervisor(
                    engine_cmd=[sys.executable, str(engine_py), sock],
                    sock_path=sock,
                    ctrl_sock_path=ctrl,
                    engine_timeout=15.0,
                    boot_parked=True,
                )
                sup.start()
                try:
                    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _make_reference_handler(park_manager.ParkClient(ctrl)))
                    port = httpd.server_address[1]
                    threading.Thread(target=httpd.serve_forever, daemon=True).start()
                    try:
                        # 1. Unauthorized /admin/resident -> 401
                        code, _ = self._http(port, "/admin/resident")
                        self.assertEqual(code, 401)

                        # 2. Authorized /admin/resident -> parked
                        code, body = self._http(port, "/admin/resident", token="test_secret_token")
                        self.assertEqual(code, 200)
                        d = json.loads(body)
                        self.assertEqual(d["resident_mask"], 0)
                        self.assertTrue(d["parked"])

                        # 3. Unauthenticated /v1/metrics -> tensorfold:parked 1
                        code, metrics = self._http(port, "/v1/metrics")
                        self.assertEqual(code, 200)
                        self.assertIn("tensorfold:parked 1", metrics)
                        self.assertIn("tensorfold:resident_mask 0", metrics)

                        # 4. /v1/chat/completions auto-parks peer & unparks engine
                        code, chat_body = self._http(
                            port,
                            "/v1/chat/completions",
                            method="POST",
                            payload={"model": "test-model", "messages": [{"role": "user", "content": "hi"}]},
                        )
                        self.assertEqual(code, 200, chat_body)
                        self.assertEqual(len(peer_calls), 1)
                        self.assertEqual(peer_calls[0][0], "Bearer test_secret_token")

                        # 5. Now resident on /admin/resident and /v1/metrics
                        code, body = self._http(port, "/admin/resident", token="test_secret_token")
                        self.assertEqual(code, 200)
                        d = json.loads(body)
                        self.assertEqual(d["resident_mask"], 1)
                        self.assertFalse(d["parked"])

                        code, metrics = self._http(port, "/v1/metrics")
                        self.assertEqual(code, 200)
                        self.assertIn("tensorfold:parked 0", metrics)
                        self.assertIn("tensorfold:resident_mask 1", metrics)

                        # 6. POST /admin/park stops engine and restores parked state
                        code, park_body = self._http(
                            port,
                            "/admin/park",
                            method="POST",
                            token="test_secret_token",
                            payload={"nodes": ["spark-sgta"], "holder": "test"},
                        )
                        self.assertEqual(code, 200, park_body)
                        pd = json.loads(park_body)
                        self.assertTrue(pd["ok"])
                        self.assertTrue(pd["parked"])
                        self.assertEqual(pd["resident_mask"], 0)
                        self.assertFalse(os.path.exists(sock))
                    finally:
                        httpd.shutdown()
                        httpd.server_close()
                finally:
                    sup.stop()
        finally:
            peer_srv.shutdown()
            peer_srv.server_close()
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
