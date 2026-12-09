"""Bound transport admission before SDK parsing, dispatch and stream allocation."""

import asyncio
import json
import math
import time
from dataclasses import dataclass
from urllib.parse import urlsplit

from starlette.requests import Request
from starlette.responses import JSONResponse

from .config import API_READ_TIMEOUT_SECONDS

DEFAULT_ALLOWED_HOSTS = ("localhost:*", "127.0.0.1:*", "[::1]:*")


@dataclass(frozen=True)
class HTTPResourceLimits:
    max_body_bytes: int = 1024 * 1024
    max_json_nodes: int = 10_000
    max_json_depth: int = 32
    max_concurrent: int = 32
    max_concurrent_per_peer: int = 4
    requests_per_minute: int = 600
    requests_per_peer_minute: int = 60
    max_rate_peers: int = 1024
    body_timeout: float = 10
    request_timeout: float = API_READ_TIMEOUT_SECONDS + 30
    max_sse_connections: int = 4
    max_sse_per_peer: int = 1
    stream_timeout: float = 120

    def __post_init__(self):
        for name, value in vars(self).items():
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive finite number")
            if name.startswith(("max_", "requests_")) and not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")


def _authority_matches(authority, allowed):
    for value in allowed:
        value = value.lower()
        if value.endswith(":*"):
            base = value[:-2]
            if authority == base or (
                authority.startswith(base + ":")
                and authority[len(base) + 1 :].isdigit()
            ):
                return True
        elif authority == value:
            return True
    return False


def validate_transport_allowlists(hosts, origins):
    hosts = tuple(hosts) if hosts is not None else None
    origins = tuple(origins) if origins is not None else None
    if hosts is not None and not hosts:
        raise ValueError("At least one explicit MCP Host is required")
    for host in hosts or ():
        if (
            not host
            or any(char in host for char in "/@?#\\\r\n ")
            or "*" in host.removesuffix(":*")
        ):
            raise ValueError(
                "MCP Hosts must be explicit authorities, optionally ending in :*"
            )
    for origin in origins or ():
        parsed = urlsplit(origin.removesuffix(":*"))
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.path
            or parsed.query
            or parsed.fragment
            or "*" in origin
        ):
            raise ValueError("MCP Origins must be explicit HTTP(S) origins")
    return (
        tuple(host.lower() for host in hosts) if hosts is not None else None,
        tuple(origin.lower() for origin in origins) if origins is not None else None,
    )


class HTTPIngressMiddleware:
    def __init__(self, app, *, limits, allowed_hosts, allowed_origins):
        self.app = app
        self.limits = limits
        self.hosts, self.origins = validate_transport_allowlists(
            allowed_hosts, allowed_origins
        )
        self.active = 0
        self.peers = {}
        self.streams = 0
        self.stream_peers = {}
        self.rates = {}
        self.window = time.monotonic()
        self.requests = 0

    def _claim(self, peer, streaming):
        now = time.monotonic()
        if now - self.window >= 60:
            self.window, self.requests = now, 0
            self.rates.clear()
        limits = self.limits
        if (
            self.requests >= limits.requests_per_minute
            or self.rates.get(peer, 0) >= limits.requests_per_peer_minute
            or (peer not in self.rates and len(self.rates) >= limits.max_rate_peers)
        ):
            return False
        self.requests += 1
        self.rates[peer] = self.rates.get(peer, 0) + 1
        if (
            self.active >= limits.max_concurrent
            or self.peers.get(peer, 0) >= limits.max_concurrent_per_peer
            or (
                streaming
                and (
                    self.streams >= limits.max_sse_connections
                    or self.stream_peers.get(peer, 0) >= limits.max_sse_per_peer
                )
            )
        ):
            return False
        self.active += 1
        self.peers[peer] = self.peers.get(peer, 0) + 1
        if streaming:
            self.streams += 1
            self.stream_peers[peer] = self.stream_peers.get(peer, 0) + 1
        return True

    def _release(self, peer, streaming):
        self.active -= 1
        self.peers[peer] -= 1
        if not self.peers[peer]:
            del self.peers[peer]
        if streaming:
            self.streams -= 1
            self.stream_peers[peer] -= 1
            if not self.stream_peers[peer]:
                del self.stream_peers[peer]

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request = Request(scope)
        hosts = request.headers.getlist("host")
        origins = request.headers.getlist("origin")
        if self.hosts is not None and (
            len(hosts) != 1 or not _authority_matches(hosts[0].lower(), self.hosts)
        ):
            return await JSONResponse({"error": "Invalid MCP Host"}, 421)(
                scope, receive, send
            )
        if (
            self.origins is not None
            and origins
            and (
                len(origins) != 1
                or not _authority_matches(origins[0].lower(), self.origins)
            )
        ):
            return await JSONResponse({"error": "MCP Origin is not allowed"}, 403)(
                scope, receive, send
            )
        if self.limits is None:
            return await self.app(scope, receive, send)
        peer = str((scope.get("client") or ("unknown", 0))[0])
        path = scope["path"]
        root = scope.get("root_path", "").rstrip("/")
        if root and (path == root or path.startswith(root + "/")):
            path = path[len(root) :]
        streaming = scope["method"] == "GET" and (
            path in {"/sse", "/mcp"} or path.startswith(("/mcp/", "/v2/"))
        )
        if not self._claim(peer, streaming):
            return await JSONResponse(
                {"error": "MCP request capacity exceeded"},
                429,
                headers={"Retry-After": "60"},
            )(scope, receive, send)
        started = finished = False

        async def limited_send(message):
            nonlocal started, finished
            if message["type"] == "http.response.start":
                started = True
            elif message["type"] == "http.response.body" and not message.get(
                "more_body", False
            ):
                finished = True
            await send(message)

        async def read_body():
            chunks = bytearray()
            lengths = request.headers.getlist("content-length")
            if lengths and (
                len(lengths) != 1 or len(lengths[0]) > 20 or not lengths[0].isdigit()
            ):
                return None, 400
            if lengths and int(lengths[0]) > self.limits.max_body_bytes:
                return None, 413
            while True:
                event = await receive()
                if event["type"] == "http.disconnect":
                    return None, 499
                if event["type"] != "http.request":
                    return None, 400
                chunk = event.get("body", b"")
                if len(chunks) + len(chunk) > self.limits.max_body_bytes:
                    return None, 413
                chunks.extend(chunk)
                if not event.get("more_body", False):
                    break
            if scope["method"] == "POST":
                try:
                    rpc = json.loads(chunks)
                    if not isinstance(rpc, dict):
                        return None, 400
                    pending, count = [(rpc, 0)], 0
                    while pending:
                        value, depth = pending.pop()
                        count += 1
                        if (
                            count > self.limits.max_json_nodes
                            or depth > self.limits.max_json_depth
                        ):
                            return None, 413
                        children = (
                            value.values()
                            if isinstance(value, dict)
                            else value
                            if isinstance(value, list)
                            else ()
                        )
                        if (
                            count + len(pending) + len(children)
                            > self.limits.max_json_nodes
                        ):
                            return None, 413
                        pending.extend((child, depth + 1) for child in children)
                except (ValueError, RecursionError, UnicodeDecodeError):
                    return None, -32700
            return bytes(chunks), None

        try:
            try:
                body, error = await asyncio.wait_for(
                    read_body(), self.limits.body_timeout
                )
            except asyncio.TimeoutError:
                error = 408
            if error is not None:
                if error == -32700:
                    return await JSONResponse(
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {"code": error, "message": "Invalid JSON"},
                        },
                        400,
                    )(scope, receive, send)
                return await JSONResponse(
                    {"error": "MCP request body rejected"}, error
                )(scope, receive, send)
            replayed = False

            async def replay():
                nonlocal replayed
                if not replayed:
                    replayed = True
                    return {"type": "http.request", "body": body, "more_body": False}
                return await receive()

            timeout = (
                self.limits.stream_timeout if streaming else self.limits.request_timeout
            )
            try:
                await asyncio.wait_for(self.app(scope, replay, limited_send), timeout)
            except asyncio.TimeoutError:
                if not started:
                    await JSONResponse({"error": "MCP request deadline exceeded"}, 504)(
                        scope, receive, send
                    )
                elif not finished:
                    await send(
                        {"type": "http.response.body", "body": b"", "more_body": False}
                    )
        finally:
            self._release(peer, streaming)
