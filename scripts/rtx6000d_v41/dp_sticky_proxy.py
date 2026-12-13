#!/usr/bin/env python3
"""Lightweight HTTP/SSE reverse proxy wrapping xtier_86kd's PrefixStickyDPRouter.

Routes OpenAI (/v1/chat/completions, /v1/responses, /v1/completions) and
Anthropic (/v1/messages) requests to SGLang's HTTP server with sticky
``X-Data-Parallel-Rank`` headers across multi-turn Coding Agent sessions.
Standard-library only (no external dependencies).
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

_HERE = Path(__file__).resolve().parent
for _cand in (_HERE, _HERE / "xtier_86kd" / "patches"):
    if (_cand / "tf500_dp_router.py").is_file():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break

from tf500_dp_router import PrefixStickyDPRouter  # noqa: E402

_HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)


def _extract_response_id(path: str, status: int, content_type: str, body: bytes) -> Optional[str]:
    if path.rstrip("/") != "/v1/responses" or status != 200:
        return None
    if "application/json" not in content_type.lower() or not body:
        return None
    try:
        data = json.loads(body)
    except Exception:
        return None
    rid = data.get("id") if isinstance(data, dict) else None
    return rid if isinstance(rid, str) and rid.strip() else None


class _StickyProxyServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        backend_host: str,
        backend_port: int,
        router: PrefixStickyDPRouter,
        timeout_s: float,
    ) -> None:
        self.backend_host = backend_host
        self.backend_port = backend_port
        self.router = router
        self.timeout_s = timeout_s
        super().__init__(server_address, _ProxyHandler)


class _ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def _forward(self, method: str) -> None:
        srv: _StickyProxyServer = self.server  # type: ignore[assignment]
        clean_path = self.path.split("?", 1)[0]

        if method == "GET" and clean_path == "/router_stats":
            body = json.dumps(srv.router.stats(), ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        req_len = int(self.headers.get("Content-Length", "0") or "0")
        raw_body = self.rfile.read(req_len) if req_len > 0 else b""

        payload = None
        if raw_body and "json" in (self.headers.get("Content-Type") or "").lower():
            try:
                parsed = json.loads(raw_body)
                if isinstance(parsed, dict):
                    payload = parsed
            except Exception:
                payload = None

        hdrs = {k: v for k, v in self.headers.items()}
        lease = srv.router.acquire(clean_path, hdrs, payload, raw_len=len(raw_body))
        ok = False
        response_id: Optional[str] = None
        conn: Optional[http.client.HTTPConnection] = None
        try:
            fwd_headers = {
                k: v for k, v in self.headers.items() if k.lower() not in _HOP_BY_HOP
            }
            if req_len > 0 or method in ("POST", "PUT", "PATCH"):
                fwd_headers["Content-Length"] = str(len(raw_body))
            if lease.rank is not None and lease.inject_headers:
                fwd_headers["X-Data-Parallel-Rank"] = str(lease.rank)
            fwd_headers["Connection"] = "close"

            conn = http.client.HTTPConnection(
                srv.backend_host, srv.backend_port, timeout=srv.timeout_s
            )
            conn.request(method, self.path, body=raw_body, headers=fwd_headers)
            resp = conn.getresponse()

            content_type = resp.getheader("Content-Type", "")
            is_sse = "text/event-stream" in content_type.lower()

            self.send_response(resp.status, resp.reason)
            for hk, hv in resp.getheaders():
                low = hk.lower()
                if low in _HOP_BY_HOP:
                    continue
                self.send_header(hk, hv)
            self.send_header("Connection", "close")

            if is_sse:
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                while True:
                    chunk = resp.read1(4096)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            else:
                resp_body = resp.read()
                self.send_header("Content-Length", str(len(resp_body)))
                self.end_headers()
                if resp_body:
                    self.wfile.write(resp_body)
                response_id = _extract_response_id(
                    clean_path, resp.status, content_type, resp_body
                )

            ok = 200 <= resp.status < 400
        except Exception as exc:
            err = json.dumps({"error": f"dp_sticky_proxy upstream failure: {exc}"}).encode("utf-8")
            try:
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(err)
            except Exception:
                pass
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
            srv.router.release(lease, ok=ok, response_id=response_id)
            self.close_connection = True

    def do_GET(self) -> None:
        self._forward("GET")

    def do_POST(self) -> None:
        self._forward("POST")

    def do_DELETE(self) -> None:
        self._forward("DELETE")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sticky DP proxy for SGLang V4.1")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--backend-host", default="127.0.0.1")
    parser.add_argument("--backend-port", type=int, default=30000)
    parser.add_argument("--dp-size", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=1800.0)
    args = parser.parse_args()

    router = PrefixStickyDPRouter(dp_size=args.dp_size, enabled=True)
    server = _StickyProxyServer(
        (args.host, args.port),
        args.backend_host,
        args.backend_port,
        router,
        args.timeout,
    )
    print(
        f"[dp_sticky_proxy] listening on {args.host}:{args.port} -> "
        f"{args.backend_host}:{args.backend_port} (dp_size={args.dp_size})",
        flush=True,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
