"""Exercise ingress ceilings before SDK work and native header-bound sessions."""

import asyncio
import json
from contextlib import AsyncExitStack
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

import httpx
from asgi_lifespan import LifespanManager
from mcp.shared.exceptions import MCPError
from starlette.responses import Response

from biel_mcp.context import RequestContext, current_request
from biel_mcp.http import MCPHTTPBoundary, create_app
from biel_mcp.http_security import HTTPIngressMiddleware, HTTPResourceLimits
from biel_mcp.sessions import InMemorySessionStore

HEADERS = {
    "Accept": "application/json, text/event-stream",
    "MCP-Protocol-Version": "2025-11-25",
}
INIT = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-11-25",
        "capabilities": {},
        "clientInfo": {"name": "security", "version": "1"},
    },
}


def scope(*, path="/mcp/docs", method="POST", peer="127.0.0.1", headers=()):
    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "root_path": "",
        "query_string": b"",
        "server": ("localhost", 80),
        "client": (peer, 1),
        "headers": [(b"host", b"localhost"), *headers],
    }


async def invoke(guard, *, request=None, chunks=(b"{}",), receiver=None):
    events = iter(
        {"type": "http.request", "body": chunk, "more_body": i < len(chunks) - 1}
        for i, chunk in enumerate(chunks)
    )
    messages = []

    async def receive():
        try:
            return next(events)
        except StopIteration:
            await asyncio.Event().wait()

    async def send(message):
        messages.append(message)

    await guard(request or scope(), receiver or receive, send)
    return messages


class IngressTests(IsolatedAsyncioTestCase):
    def guard(self, app=None, **limits):
        self.calls = []

        async def downstream(scope, receive, send):
            self.calls.append(await receive())
            await Response(status_code=204)(scope, receive, send)

        return HTTPIngressMiddleware(
            app or downstream,
            limits=HTTPResourceLimits(**limits),
            allowed_hosts=["localhost"],
            allowed_origins=[],
        )

    async def test_default_policy_delegates_streams_without_new_deadlines_or_admission(
        self,
    ):
        async def downstream(scope, receive, send):
            await Response(status_code=204)(scope, receive, send)

        guard = HTTPIngressMiddleware(
            downstream, limits=None, allowed_hosts=None, allowed_origins=None
        )
        with patch("biel_mcp.http_security.asyncio", SimpleNamespace()):
            messages = await invoke(guard, request=scope(path="/sse", method="GET"))
        self.assertEqual(messages[0]["status"], 204)
        self.assertEqual(guard.active, 0)
        self.assertEqual(guard.rates, {})

    async def test_declared_oversize_never_reads_or_dispatches(self):
        guard = self.guard(max_body_bytes=8)

        async def must_not_read():
            raise AssertionError("Read an excessive declared body")

        messages = await invoke(
            guard,
            request=scope(headers=[(b"content-length", b"9")]),
            receiver=must_not_read,
        )
        self.assertEqual(messages[0]["status"], 413)
        self.assertEqual(self.calls, [])

    async def test_chunked_overflow_and_batch_and_complexity_never_dispatch(self):
        for chunks, limits, status in (
            ([b"1234", b"56789"], {"max_body_bytes": 8}, 413),
            ([b'[{"method":"ping"}]'], {}, 400),
            (
                [json.dumps({"method": "ping", "params": [0] * 20}).encode()],
                {"max_json_nodes": 10},
                413,
            ),
        ):
            with self.subTest(status=status, limits=limits):
                guard = self.guard(**limits)
                messages = await invoke(guard, chunks=chunks)
                self.assertEqual(messages[0]["status"], status)
                self.assertEqual(self.calls, [])
                self.assertEqual(guard.active, 0)

    async def test_body_deadline_and_disconnect_release_admission(self):
        guard = self.guard(body_timeout=0.01)

        async def slow():
            await asyncio.Event().wait()

        messages = await invoke(guard, receiver=slow)
        self.assertEqual(messages[0]["status"], 408)
        self.assertEqual(guard.active, 0)
        self.assertEqual(self.calls, [])

    async def test_valid_body_is_replayed_without_changes(self):
        guard = self.guard()
        messages = await invoke(guard, chunks=[b'{"method":', b'"ping"}'])
        self.assertEqual(messages[0]["status"], 204)
        self.assertEqual(
            self.calls,
            [
                {
                    "type": "http.request",
                    "body": b'{"method":"ping"}',
                    "more_body": False,
                }
            ],
        )

    async def test_concurrency_and_cancellation_release_every_slot(self):
        entered, finish = asyncio.Event(), asyncio.Event()

        async def downstream(scope, receive, send):
            entered.set()
            await finish.wait()
            await Response(status_code=204)(scope, receive, send)

        guard = self.guard(downstream, max_concurrent=1)
        first = asyncio.create_task(invoke(guard))
        await entered.wait()
        rejected = await invoke(guard, request=scope(peer="127.0.0.2"))
        self.assertEqual(rejected[0]["status"], 429)
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        self.assertEqual(guard.active, 0)
        self.assertEqual(guard.peers, {})
        finish.set()
        self.assertEqual((await invoke(guard))[0]["status"], 204)

    async def test_rate_state_is_bounded_and_forwarded_headers_do_not_change_identity(
        self,
    ):
        guard = self.guard(max_rate_peers=2, requests_per_peer_minute=1)
        self.assertEqual((await invoke(guard))[0]["status"], 204)
        self.assertEqual(
            (
                await invoke(
                    guard, request=scope(headers=[(b"x-forwarded-for", b"8.8.8.8")])
                )
            )[0]["status"],
            429,
        )
        self.assertEqual(
            (await invoke(guard, request=scope(peer="127.0.0.2")))[0]["status"], 204
        )
        self.assertEqual(
            (await invoke(guard, request=scope(peer="127.0.0.3")))[0]["status"], 429
        )
        self.assertEqual(len(guard.rates), 2)

    async def test_stream_admission_lifetime_and_response_start_are_bounded(self):
        entered = asyncio.Event()

        async def stream(scope, receive, send):
            await send({"type": "http.response.start", "status": 200, "headers": []})
            entered.set()
            await asyncio.Event().wait()

        guard = self.guard(stream, stream_timeout=0.05, max_sse_connections=1)
        task = asyncio.create_task(
            invoke(guard, request=scope(path="/sse", method="GET"))
        )
        await entered.wait()
        rejected = await invoke(
            guard, request=scope(path="/sse", method="GET", peer="127.0.0.2")
        )
        self.assertEqual(rejected[0]["status"], 429)
        messages = await task
        self.assertEqual(
            [
                message["status"]
                for message in messages
                if message["type"] == "http.response.start"
            ],
            [200],
        )
        self.assertFalse(messages[-1].get("more_body", False))
        self.assertEqual(guard.streams, 0)
        self.assertEqual(guard.stream_peers, {})

    async def test_unfinished_rpc_deadline_never_dispatches_a_second_response(self):
        async def blocked(scope, receive, send):
            await asyncio.Event().wait()

        guard = self.guard(blocked, request_timeout=0.01)
        self.assertEqual((await invoke(guard))[0]["status"], 504)
        self.assertEqual(guard.active, 0)


class SDKPolicyTests(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.stack = AsyncExitStack()
        await self.stack.__aenter__()
        self.addAsyncCleanup(self.stack.aclose)
        self.upstream_calls = []

        def backend(request):
            self.upstream_calls.append(request)
            return httpx.Response(200, json={"results": []})

        upstream = await self.stack.enter_async_context(
            httpx.AsyncClient(transport=httpx.MockTransport(backend))
        )
        self.store = InMemorySessionStore()
        self.app = create_app(
            client=upstream,
            store=self.store,
            conversation_store=self.store,
            allowed_hosts=["mcp.test"],
            allowed_origins=["https://docs.test"],
            enable_sse=False,
            allow_legacy_query_api_key=False,
            require_session_api_key=True,
            http_limits=HTTPResourceLimits(),
        )
        await self.stack.enter_async_context(LifespanManager(self.app))
        self.client = await self.stack.enter_async_context(
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self.app),
                base_url="http://mcp.test",
                headers=HEADERS,
            )
        )

    async def test_native_header_handshake_works_but_query_credentials_are_rejected(
        self,
    ):
        response = await self.client.post("/mcp/docs?api_key=URL_SECRET", json=INIT)
        self.assertEqual(response.status_code, 400)
        self.assertNotIn("URL_SECRET", response.text)
        response = await self.client.post(
            "/mcp/docs", json=INIT, headers={"Authorization": "Api-Key private-key"}
        )
        self.assertEqual(response.status_code, 200, response.text)
        identifier = response.headers["Mcp-Session-Id"]
        authorization = {
            "Mcp-Session-Id": identifier,
            "Authorization": "Api-Key private-key",
        }
        await self.client.post(
            "/mcp/docs",
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
            headers=authorization,
        )
        called = await self.client.post(
            "/mcp/docs",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "biel_search", "arguments": {"query": "auth"}},
            },
            headers=authorization,
        )
        self.assertEqual(called.status_code, 200, called.text)
        self.assertFalse(called.json()["result"]["isError"])
        self.assertEqual(
            self.upstream_calls[-1].headers["Authorization"], "Api-Key private-key"
        )
        requests_before_denial = len(self.upstream_calls)
        for headers in ({}, {"Authorization": "Api-Key other-key"}):
            denied = await self.client.delete(
                "/mcp/docs", headers={"Mcp-Session-Id": identifier, **headers}
            )
            self.assertEqual(denied.status_code, 404)
        accepted = await self.client.delete(
            "/mcp/docs",
            headers={
                "Mcp-Session-Id": identifier,
                "Authorization": "Api-Key private-key",
            },
        )
        self.assertEqual(accepted.status_code, 200)
        self.assertEqual(len(self.upstream_calls), requests_before_denial)

    async def test_mounted_sdk_app_preserves_root_path_and_explicit_transport_policy(
        self,
    ):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app, root_path="/bridge"),
            headers=HEADERS,
        ) as mounted:
            response = await mounted.post(
                "http://mcp.test/bridge/mcp/docs",
                json=INIT,
                headers={"Authorization": "Api-Key mounted-key"},
            )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("Mcp-Session-Id", response.headers)
        self.assertEqual(self.upstream_calls, [])

    async def test_unlisted_hosts_origins_and_sse_are_rejected(self):
        host = await self.client.post(
            "/mcp/docs", json=INIT, headers={"Host": "evil.test"}
        )
        origin = await self.client.post(
            "/mcp/docs", json=INIT, headers={"Origin": "https://evil.test"}
        )
        self.assertEqual(host.status_code, 421)
        self.assertEqual(origin.status_code, 403)
        self.assertEqual(
            (await self.client.get("/sse?project_slug=docs")).status_code, 404
        )
        self.assertEqual(self.store.sessions, {})

    async def test_cors_is_an_explicit_allowlist_and_never_uses_wildcard(self):
        accepted = await self.client.options(
            "/mcp/docs",
            headers={
                "Origin": "https://docs.test",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Authorization,Content-Type",
            },
        )
        self.assertEqual(accepted.status_code, 200)
        self.assertEqual(
            accepted.headers["Access-Control-Allow-Origin"], "https://docs.test"
        )
        denied = await self.client.options(
            "/mcp/docs",
            headers={
                "Origin": "https://evil.test",
                "Access-Control-Request-Method": "POST",
            },
        )
        self.assertEqual(denied.status_code, 403)
        self.assertNotIn("Access-Control-Allow-Origin", denied.headers)


class ToolAdmissionTests(IsolatedAsyncioTestCase):
    async def test_sse_tool_execution_has_its_own_concurrency_and_deadline_budget(self):
        boundary = MCPHTTPBoundary(
            SimpleNamespace(
                state=SimpleNamespace(
                    http_limits=HTTPResourceLimits(
                        max_concurrent_per_peer=1, request_timeout=0.03
                    )
                )
            ),
            None,
        )
        ctx = SimpleNamespace(method="tools/call", request=None)
        entered = asyncio.Event()

        async def pending(_):
            entered.set()
            await asyncio.Event().wait()

        token = current_request.set(RequestContext(defaults={"client_ip": "127.0.0.1"}))
        try:
            first = asyncio.create_task(boundary.limit_rpc(ctx, pending))
            await entered.wait()
            with self.assertRaises(MCPError):
                await boundary.limit_rpc(ctx, pending)
            with self.assertRaises(MCPError):
                await first
            self.assertEqual(boundary.rpc_active, 0)
            self.assertEqual(boundary.rpc_peers, {})
        finally:
            current_request.reset(token)


class ConfigurationTests(TestCase):
    def test_wildcard_hosts_and_origins_cannot_disable_the_security_boundary(self):
        for settings in ({"allowed_hosts": ["*"]}, {"allowed_origins": ["*"]}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                create_app(**settings)

    def test_standalone_listener_preserves_existing_defaults(
        self,
    ):
        with (
            patch.dict("os.environ", {}, clear=True),
            patch("biel_mcp.server.uvicorn.run") as run,
        ):
            from biel_mcp.server import main

            main()
        self.assertEqual(run.call_args.kwargs["host"], "0.0.0.0")
        self.assertTrue(run.call_args.kwargs["proxy_headers"])
        self.assertFalse(run.call_args.kwargs["access_log"])

    def test_standalone_hardening_can_be_selected_explicitly(self):
        environment = {
            "BIEL_MCP_HOST": "127.0.0.1",
            "BIEL_MCP_ALLOWED_HOSTS": "mcp.example",
            "BIEL_MCP_ALLOWED_ORIGINS": "https://docs.example",
            "BIEL_MCP_ENABLE_SSE": "false",
            "BIEL_MCP_ALLOW_LEGACY_QUERY_API_KEY": "false",
            "BIEL_MCP_REQUIRE_SESSION_API_KEY": "true",
            "BIEL_MCP_PROXY_HEADERS": "false",
        }
        with (
            patch.dict("os.environ", environment, clear=True),
            patch("biel_mcp.server.uvicorn.run") as run,
        ):
            from biel_mcp.server import main

            main()
        application = run.call_args.args[0]
        self.assertEqual(run.call_args.kwargs["host"], "127.0.0.1")
        self.assertFalse(run.call_args.kwargs["proxy_headers"])
        self.assertFalse(application.state.allow_legacy_query_api_key)
        self.assertTrue(application.state.require_session_api_key)
        self.assertFalse(hasattr(application.state, "sse_server"))
