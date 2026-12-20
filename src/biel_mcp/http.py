"""SDK transports with Biel-owned, optionally shared application sessions."""

import asyncio
import hmac
import re
from contextlib import asynccontextmanager
from urllib.parse import parse_qs, quote, urlsplit

from mcp.server.transport_security import TransportSecuritySettings
from mcp.shared.exceptions import MCPError
from mcp.shared.jsonrpc_dispatcher import progress_token_from_params
from mcp.types import ErrorData, JSONRPCError
from mcp.types.version import HANDSHAKE_PROTOCOL_VERSIONS
from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from .api import (
    extract_client_info,
    get_client_ip,
    get_user_agent,
    normalize_base_url,
    resolve_base_url,
)
from .config import (
    DEFAULT_BASE_URL,
    HEARTBEAT_INTERVAL,
    SERVER_NAME,
    SERVER_VERSION,
)
from .context import RequestContext, current_request
from .http_security import (
    HTTPIngressMiddleware,
    HTTPResourceLimits,
    validate_transport_allowlists,
)
from .sessions import SessionCapacityError, SessionManager
from .slow_responses import SlowResponse, accepts_event_stream
from .tools import create_server

ENDPOINT = re.compile(r"(?:/mcp/([A-Za-z0-9_-]+)|/v2/([A-Za-z0-9_-]+)/mcp)")


def session_error(message="Session unavailable. Initialize a new connection."):
    error = JSONRPCError(
        jsonrpc="2.0", id=None, error=ErrorData(code=-32000, message=message)
    )
    return JSONResponse(
        error.model_dump(by_alias=True, exclude_unset=True), status_code=404
    )


def request_api_key(request, *, allow_legacy_query_api_key=True):
    """Accept the existing query credential and an additive Api-Key header."""
    query = request.query_params.getlist("api_key")
    authorization = request.headers.getlist("authorization")
    if len(authorization) > 1 or len(query) > 1:
        raise ValueError("Ambiguous MCP credentials")
    if query and not allow_legacy_query_api_key:
        raise ValueError(
            "Use the Authorization: Api-Key header instead of URL credentials"
        )
    key = ""
    if authorization:
        scheme, separator, key = authorization[0].partition(" ")
        if scheme.lower() != "api-key" or not separator or not key.strip():
            raise ValueError("Authorization must use the Api-Key scheme")
        key = key.strip()
    if query:
        if authorization and not hmac.compare_digest(key, query[0]):
            raise ValueError("Conflicting MCP credentials")
        key = query[0]
    if len(key) > 4096 or any(ord(char) < 33 or ord(char) > 126 for char in key):
        raise ValueError("Invalid MCP credential")
    return key


class MCPHTTPBoundary:
    """Bind trusted connection configuration before entering SDK handlers."""

    def __init__(
        self, owner, http_app, sse_app=None, *, heartbeat_interval=HEARTBEAT_INTERVAL
    ):
        self.owner = owner
        self.heartbeat_interval = heartbeat_interval
        self.http_app = http_app
        self.sse_app = sse_app
        self.sse_connections = {}
        self.rpc_active = 0
        self.rpc_peers = {}

    async def track_progress(self, ctx, call_next):
        if ctx.method == "tools/call" and ctx.request is not None:
            ctx.request.scope["biel_mcp_progress_token"] = progress_token_from_params(
                ctx.params
            )
        return await call_next(ctx)

    async def limit_rpc(self, ctx, call_next):
        if ctx.method != "tools/call" or self.owner.state.http_limits is None:
            return await call_next(ctx)
        context = current_request.get()
        scope = ctx.request.scope if ctx.request is not None else {}
        context = scope.get("biel_mcp_context", context)
        peer = context.defaults.get("client_ip", "unknown") if context else "unknown"
        limits = self.owner.state.http_limits
        if (
            self.rpc_active >= limits.max_concurrent
            or self.rpc_peers.get(peer, 0) >= limits.max_concurrent_per_peer
        ):
            raise MCPError(code=-32000, message="Tool execution capacity exceeded")
        self.rpc_active += 1
        self.rpc_peers[peer] = self.rpc_peers.get(peer, 0) + 1
        try:
            try:
                return await asyncio.wait_for(call_next(ctx), limits.request_timeout)
            except asyncio.TimeoutError:
                raise MCPError(
                    code=-32000, message="Tool execution deadline exceeded"
                ) from None
        finally:
            self.rpc_active -= 1
            self.rpc_peers[peer] -= 1
            if not self.rpc_peers[peer]:
                del self.rpc_peers[peer]

    async def initialize(self, ctx, call_next):
        context = current_request.get()
        scope = ctx.request.scope if ctx.request is not None else {}
        context = scope.get("biel_mcp_context", context)
        if context is None or not scope.get("biel_mcp_legacy_http"):
            return await call_next(ctx)
        if ctx.method != "initialize":
            if not context.session_id and not ctx.method.startswith("notifications/"):
                scope["biel_mcp_response_status"] = 400
                raise MCPError(code=-32000, message="MCP-Session-Id header required")
            return await call_next(ctx)

        result = await call_next(ctx)
        name, version = extract_client_info({"params": ctx.params})
        if context.session_id:
            await context.sessions.record_client_info(context.session_id, name, version)
        else:
            fields = {
                name: context.defaults.get(name, "")
                for name in (
                    "project_slug",
                    "api_key",
                    "base_url",
                    "domain",
                    "metadata",
                )
            }
            try:
                context.session_id = await context.sessions.create_session(
                    **fields,
                    client_name=name,
                    client_version=version,
                    source_id=context.defaults.get("client_ip", "unknown"),
                )
            except SessionCapacityError:
                scope["biel_mcp_response_status"] = 429
                raise MCPError(
                    code=-32000, message="Session capacity exceeded"
                ) from None
        scope["biel_mcp_response_session_id"] = context.session_id
        return result

    async def __call__(self, scope, receive, send):
        root_path = scope.get("root_path", "").rstrip("/")
        path = scope["path"]
        if root_path and (path == root_path or path.startswith(root_path + "/")):
            path = path[len(root_path) :]

        request = Request(scope, receive)
        try:
            api_key = request_api_key(
                request,
                allow_legacy_query_api_key=self.owner.state.allow_legacy_query_api_key,
            )
        except ValueError as error:
            return await JSONResponse({"error": str(error)}, 400)(scope, receive, send)
        credentials_present = bool(
            request.headers.getlist("authorization")
            or request.query_params.getlist("api_key")
        )
        if self.sse_app is not None and path == "/messages/":
            context = self.sse_connections.get(request.query_params.get("session_id"))
            if context is None or (
                (credentials_present or self.owner.state.require_session_api_key)
                and not hmac.compare_digest(
                    context.defaults.get("api_key", ""), api_key
                )
            ):
                return await session_error()(scope, receive, send)
            if context is not None:
                context = RequestContext(
                    defaults={
                        **context.defaults,
                        "client_ip": get_client_ip(request),
                        "user_agent": get_user_agent(request),
                    },
                    sessions=context.sessions,
                    conversations=context.conversations,
                    transport="sse",
                )
                scope = {**scope, "biel_mcp_context": context}
            token = current_request.set(context)
            try:
                return await self.sse_app(scope, receive, send)
            finally:
                current_request.reset(token)
        is_sse = self.sse_app is not None and path == "/sse"
        match = ENDPOINT.fullmatch(path)
        if not match and not is_sse:
            return await JSONResponse({"error": "Not found"}, 404)(scope, receive, send)

        request = Request(scope, receive)
        if request.method == "OPTIONS":
            return await Response(status_code=204)(scope, receive, send)
        if is_sse and request.method != "GET":
            return await Response(status_code=405, headers={"Allow": "GET"})(
                scope, receive, send
            )
        state = self.owner.state
        base_url = resolve_base_url(
            request.query_params.get("base_url"),
            state.allowed_base_urls,
            state.api_base_url,
        )
        if base_url is None:
            return await JSONResponse(
                {"error": "base_url is not an allowed Biel.ai instance"}, 400
            )(scope, receive, send)

        project_slug = (
            request.query_params.get("project_slug", "")
            if is_sse
            else next(value for value in match.groups() if value is not None)
        )
        if not project_slug or not re.fullmatch(r"[A-Za-z0-9_-]+", project_slug):
            return await JSONResponse({"error": "Invalid project slug"}, 400)(
                scope, receive, send
            )
        defaults = {
            "project_slug": project_slug,
            "api_key": api_key,
            "base_url": base_url,
            "domain": request.query_params.get("domain", ""),
            "metadata": request.query_params.get("metadata", ""),
            "client_ip": get_client_ip(request),
            "user_agent": get_user_agent(request),
        }
        protocol = request.headers.get("mcp-protocol-version")
        legacy = not is_sse and (
            protocol is None or protocol in HANDSHAKE_PROTOCOL_VERSIONS
        )
        session_id = request.headers.get("mcp-session-id") if legacy else None
        await state.session_manager.cleanup_expired_sessions()
        await state.conversation_manager.cleanup_expired_sessions()
        if session_id:
            session = await state.session_manager.get_session(session_id)
            if (
                session is None
                or session.get("project_slug") != project_slug
                or (
                    (credentials_present or state.require_session_api_key)
                    and not hmac.compare_digest(session.get("api_key", ""), api_key)
                )
                or normalize_base_url(session.get("base_url", "")) != base_url
            ):
                return await session_error()(scope, receive, send)
            if (
                normalize_base_url(session.get("base_url", ""))
                not in state.allowed_base_urls
            ):
                return await session_error()(scope, receive, send)
            defaults.update(
                {key: value for key, value in session.items() if isinstance(value, str)}
            )
            defaults["client_ip"] = get_client_ip(request)
            defaults["user_agent"] = get_user_agent(request)
        if not is_sse and request.method == "DELETE":
            if not session_id:
                return await JSONResponse(
                    {"error": "MCP-Session-Id header required"}, 400
                )(scope, receive, send)
            await state.session_manager.delete_session(session_id)
            return await JSONResponse(
                {"message": "Session terminated"}, status_code=200
            )(scope, receive, send)

        context = RequestContext(
            defaults=defaults,
            session_id=session_id,
            sessions=state.session_manager,
            conversations=state.conversation_manager,
            transport="sse" if is_sse else "streamable_http",
        )
        rewritten = {
            **scope,
            "biel_mcp_context": context,
            "biel_mcp_legacy_http": legacy,
        }
        target = self.sse_app if is_sse else self.http_app
        if not is_sse:
            sdk_path = f"{root_path}/mcp"
            rewritten.update(
                path=sdk_path, raw_path=quote(sdk_path, safe="/").encode("ascii")
            )

        endpoint_buffer = bytearray()
        sse_identifier = None

        async def application_send(message):
            nonlocal sse_identifier
            if (
                is_sse
                and sse_identifier is None
                and len(endpoint_buffer) < 4096
                and message["type"] == "http.response.body"
            ):
                # Observe only the SDK's routing announcement, never tool payloads.
                endpoint_buffer.extend(
                    message.get("body", b"")[: 4096 - len(endpoint_buffer)]
                )
                frame = bytes(endpoint_buffer).replace(b"\r\n", b"\n").split(b"\n\n", 1)
                if len(frame) == 2 and frame[0].startswith(b"event: endpoint\n"):
                    data = next(
                        (
                            line[5:].strip()
                            for line in frame[0].splitlines()
                            if line.startswith(b"data:")
                        ),
                        b"",
                    )
                    values = parse_qs(urlsplit(data.decode("utf-8")).query)
                    identifiers = values.get("session_id", [])
                    if len(identifiers) == 1:
                        sse_identifier = identifiers[0]
                        self.sse_connections[sse_identifier] = context
                    endpoint_buffer.clear()
            if message["type"] == "http.response.start":
                if rewritten.get("biel_mcp_response_status"):
                    message = {
                        **message,
                        "status": rewritten["biel_mcp_response_status"],
                    }
                if identifier := rewritten.get("biel_mcp_response_session_id"):
                    message = {
                        **message,
                        "headers": [
                            *message.get("headers", []),
                            (b"mcp-session-id", identifier.encode("ascii")),
                        ],
                    }
            await send(message)

        token = current_request.set(context)
        try:
            if not is_sse and accepts_event_stream(scope):
                response = SlowResponse(
                    scope=rewritten,
                    send=application_send,
                    interval=self.heartbeat_interval,
                )
                return await response.run(target, receive)
            return await target(rewritten, receive, application_send)
        finally:
            current_request.reset(token)
            if sse_identifier is not None:
                self.sse_connections.pop(sse_identifier, None)


def create_app(
    *,
    store=None,
    conversation_store=None,
    api_base_url=DEFAULT_BASE_URL,
    allowed_base_urls=None,
    client=None,
    enable_sse=True,
    allowed_hosts=None,
    allowed_origins=None,
    http_limits: HTTPResourceLimits | None = None,
    allow_legacy_query_api_key=True,
    require_session_api_key=False,
    heartbeat_interval=HEARTBEAT_INTERVAL,
):
    """Create an independent app; the ASGI host must run its lifespan."""
    hosts, origins = validate_transport_allowlists(allowed_hosts, allowed_origins)
    limits = http_limits
    app = Starlette()
    app.state.allow_legacy_query_api_key = allow_legacy_query_api_key
    app.state.require_session_api_key = require_session_api_key
    app.state.http_limits = limits
    app.state.session_manager = SessionManager(store=store, kind="transport")
    app.state.conversation_manager = SessionManager(
        store=conversation_store, kind="conversation"
    )
    app.state.api_base_url = normalize_base_url(api_base_url)
    app.state.allowed_base_urls = frozenset(
        normalize_base_url(url)
        for url in (
            allowed_base_urls if allowed_base_urls is not None else {api_base_url}
        )
    )
    boundary = MCPHTTPBoundary(app, None, heartbeat_interval=heartbeat_interval)
    server = create_server(
        client=client,
        middleware=[boundary.track_progress, boundary.limit_rpc, boundary.initialize],
    )
    # Hosting retains Host/Origin ownership unless explicit allowlists are supplied.
    security = TransportSecuritySettings(enable_dns_rebinding_protection=False)
    body_limits = {"max_request_body_size": limits.max_body_bytes} if limits else {}
    boundary.http_app = server.streamable_http_app(
        stateless_http=True,
        json_response=True,
        **body_limits,
        transport_security=security,
    )
    if enable_sse:
        sse_server = create_server(client=client, middleware=[boundary.limit_rpc])
        boundary.sse_app = sse_server.sse_app(
            transport_security=security, **body_limits
        )
        app.state.sse_server = sse_server
    app.state.mcp_server = server

    @asynccontextmanager
    async def lifespan(application):
        async with server.session_manager.run():
            yield

    async def health(request):
        return JSONResponse(
            {"status": "ok", "service": SERVER_NAME, "version": SERVER_VERSION}
        )

    app.router.lifespan_context = lifespan
    app.router.routes.extend(
        [
            Route("/", endpoint=health),
            Route("/health", endpoint=health),
            Route(
                "/{path:path}",
                endpoint=boundary,
                methods=["GET", "POST", "DELETE", "OPTIONS"],
            ),
        ]
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(origins) if origins is not None else ["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["Mcp-Session-Id"],
    )
    app.add_middleware(
        HTTPIngressMiddleware,
        limits=limits,
        allowed_hosts=hosts,
        allowed_origins=origins,
    )
    return app
