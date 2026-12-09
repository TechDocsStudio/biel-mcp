"""Exercise bounded upstream streams and tool authority through the real SDK."""

import asyncio
import gzip
import json
from dataclasses import replace
from unittest import IsolatedAsyncioTestCase, TestCase

import httpx
from mcp import Client
from starlette.requests import Request

from biel_mcp import api
from biel_mcp.config import SessionLimits, UpstreamLimits
from biel_mcp.context import RequestContext, current_request
from biel_mcp.sessions import InMemorySessionStore, SessionManager
from biel_mcp.tools import create_server


class Stream(httpx.AsyncByteStream):
    def __init__(self, chunks, *, gate=None):
        self.chunks, self.gate = chunks, gate
        self.started = asyncio.Event()
        self.closed = False
        self.reads = 0

    async def __aiter__(self):
        self.started.set()
        if self.gate is not None:
            await self.gate.wait()
        for chunk in self.chunks:
            self.reads += 1
            yield chunk

    async def aclose(self):
        self.closed = True


def answer():
    return {
        "chat_uuid": "chat",
        "restore_token": "capability",
        "ai_message": {"message": "Safe answer", "sources": []},
    }


class ClientIPSecurityTest(TestCase):
    def request(self, headers, peer="198.51.100.10"):
        return Request(
            {
                "type": "http",
                "client": (peer, 1),
                "headers": [
                    (key.encode(), value.encode()) for key, value in headers.items()
                ],
            }
        )

    def test_public_forwarded_headers_cannot_spoof_relay_identity(self):
        request = self.request(
            {
                "cf-connecting-ip": "203.0.113.1",
                "x-real-ip": "203.0.113.2",
                "x-forwarded-for": "203.0.113.3",
            }
        )
        self.assertEqual(api.get_client_ip(request), "198.51.100.10")

    def test_explicit_proxy_cidr_peels_only_verified_rightmost_hops(self):
        request = self.request(
            {"x-forwarded-for": "203.0.113.1, 198.51.100.22, 10.1.1.1"}, "10.2.2.2"
        )
        self.assertEqual(
            api.get_client_ip(request, trusted_proxy_cidrs=("10.0.0.0/8",)),
            "198.51.100.22",
        )
        for forwarded in ("invalid", ",".join(["198.51.100.22"] * 10)):
            with self.subTest(forwarded=forwarded):
                self.assertEqual(
                    api.get_client_ip(
                        self.request({"x-forwarded-for": forwarded}, "10.2.2.2"),
                        trusted_proxy_cidrs=("10.0.0.0/8",),
                    ),
                    "10.2.2.2",
                )


class UpstreamSecurityTest(IsolatedAsyncioTestCase):
    async def query(self, stream, *, headers=None, limits=None, mode="answer"):
        self.requests = []

        def backend(request):
            self.requests.append(request)
            return httpx.Response(200, stream=stream, headers=headers)

        async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as client:
            return await api.query_biel_api(
                {"message": "question", "project_slug": "docs", "mode": mode},
                client=client,
                budget=api.UpstreamBudget(limits),
            )

    async def test_declared_and_chunked_response_limits_close_streams(self):
        limits = replace(UpstreamLimits(), max_wire_bytes=64, max_decoded_bytes=64)
        declared = Stream([b"secret"])
        result, _, _ = await self.query(
            declared, headers={"Content-Length": "65"}, limits=limits
        )
        self.assertTrue(result["isError"])
        self.assertEqual(declared.reads, 0)
        self.assertTrue(declared.closed)
        chunked = Stream([b"x" * 40, b"y" * 40])
        result, _, _ = await self.query(chunked, limits=limits)
        self.assertTrue(result["isError"])
        self.assertTrue(chunked.closed)
        self.assertNotIn("secret", str(result))

    async def test_gzip_bomb_is_stopped_at_decoded_budget(self):
        stream = Stream([gzip.compress(b"x" * 100000)])
        limits = replace(UpstreamLimits(), max_wire_bytes=1024, max_decoded_bytes=256)
        result, _, _ = await self.query(
            stream, headers={"Content-Encoding": "gzip"}, limits=limits
        )
        self.assertTrue(result["isError"])
        self.assertTrue(stream.closed)
        self.assertEqual(self.requests[0].headers["Accept-Encoding"], "gzip, deflate")

    async def test_valid_gzip_and_result_complexity_limits(self):
        stream = Stream([gzip.compress(json.dumps(answer()).encode())])
        result, chat, token = await self.query(
            stream, headers={"Content-Encoding": "gzip"}
        )
        self.assertFalse(result["isError"])
        self.assertEqual((chat, token), ("chat", "capability"))
        for limits in (
            replace(UpstreamLimits(), max_result_bytes=8),
            replace(UpstreamLimits(), max_json_nodes=2),
        ):
            result, _, _ = await self.query(
                Stream([json.dumps(answer()).encode()]), limits=limits
            )
            self.assertTrue(result["isError"])

    async def test_total_deadline_closes_a_stalled_stream_and_releases_admission(self):
        stream = Stream([], gate=asyncio.Event())
        result, _, _ = await self.query(
            stream, limits=replace(UpstreamLimits(), total_timeout=0.01)
        )
        self.assertTrue(result["isError"])
        self.assertIn("Timeout", str(result))
        self.assertTrue(stream.closed)

    async def test_parallel_admission_rejects_before_backend_and_cancel_reclaims_slot(
        self,
    ):
        stream = Stream([], gate=asyncio.Event())
        requests = []

        def backend(request):
            requests.append(request)
            return httpx.Response(200, stream=stream)

        budget = api.UpstreamBudget(
            replace(UpstreamLimits(), max_concurrent=1, max_source_concurrent=1)
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as client:
            pending = asyncio.create_task(
                api.query_biel_ai(
                    {"message": "question"},
                    {"project_slug": "docs"},
                    client=client,
                    budget=budget,
                )
            )
            await asyncio.wait_for(stream.started.wait(), 1)
            rejected, _, _ = await api.query_biel_ai(
                {"message": "second"},
                {"project_slug": "other"},
                client=client,
                budget=budget,
            )
            self.assertTrue(rejected["isError"])
            self.assertEqual(len(requests), 1)
            pending.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await pending
        self.assertTrue(stream.closed)
        self.assertEqual((budget._active, dict(budget._sources)), (0, {}))

    async def test_explicit_direct_api_bounds_reject_before_network(self):
        requests = []

        def backend(request):
            requests.append(request)
            return httpx.Response(200, json=answer())

        async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as client:
            for field, value in (
                ("message", "x" * 10001),
                ("metadata", "x" * 8193),
                ("domain", "x" * 2049),
                ("api_key", "x" * 4097),
            ):
                result, _, _ = await api.query_biel_ai(
                    {"message": "question", field: value},
                    {"project_slug": "docs"},
                    client=client,
                    budget=api.UpstreamBudget(),
                )
                self.assertTrue(result["isError"])
        self.assertEqual(requests, [])


class DefaultAPICompatibilityTest(IsolatedAsyncioTestCase):
    async def test_explicit_api_key_preserves_override_of_connection_default(self):
        requests = []

        def backend(request):
            requests.append(request)
            return httpx.Response(200, json=answer())

        async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as client:
            for captured_key in ("", "key-a"):
                result, _, _ = await api.query_biel_ai(
                    {"message": "question", "api_key": "key-b"},
                    {"project_slug": "docs", "api_key": captured_key},
                    client=client,
                )
                self.assertFalse(result["isError"], result)
                self.assertEqual(requests[-1].headers["Authorization"], "Api-Key key-b")
        self.assertEqual(len(requests), 2)

    async def test_default_lengths_and_large_decoded_response_reach_the_backend(self):
        requests = []
        payload = answer()
        text = "x" * (2 * 1024 * 1024 + 1)
        payload["ai_message"]["message"] = text
        streams = []

        def backend(request):
            requests.append(request)
            if request.url.path.endswith("/search/"):
                return httpx.Response(200, json={"results": []})
            stream = Stream([json.dumps(payload).encode()])
            streams.append(stream)
            return httpx.Response(200, stream=stream)

        async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as client:
            result, chat, token = await api.query_biel_ai(
                {
                    "message": "m" * 10001,
                    "metadata": "d" * 8193,
                    "domain": "https://example.com/" + "p" * 2049,
                    "api_key": "k" * 4097,
                },
                {"project_slug": "docs"},
                client=client,
            )
            self.assertFalse(result["isError"], str(result)[:100])
            self.assertTrue(result["content"][0]["text"].endswith(text))
            self.assertEqual((chat, token), ("chat", "capability"))
            self.assertEqual(len(json.loads(requests[0].content)["message"]), 10001)
            result, _, _ = await api.query_biel_search(
                {"query": "q" * 4001}, {"project_slug": "docs"}, client=client
            )
            self.assertFalse(result["isError"], result)
            self.assertEqual(len(requests[-1].url.params["q"]), 4001)
        self.assertTrue(all(stream.closed for stream in streams))

    async def test_default_gzip_decoding_and_client_encoding_preferences_are_preserved(
        self,
    ):
        requests = []
        compressed = gzip.compress(json.dumps(answer()).encode())
        stream = Stream([compressed])

        def backend(request):
            requests.append(request)
            return httpx.Response(
                200, stream=stream, headers={"Content-Encoding": "gzip"}
            )

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(backend),
            headers={"Accept-Encoding": "gzip, br"},
        ) as client:
            result, _, _ = await api.query_biel_ai(
                {"message": "question"}, {"project_slug": "docs"}, client=client
            )
        self.assertFalse(result["isError"], result)
        self.assertEqual(requests[0].headers["Accept-Encoding"], "gzip, br")
        self.assertTrue(stream.closed)

    async def test_default_does_not_add_global_or_source_admission(self):
        gate, entered = asyncio.Event(), asyncio.Event()
        streams = []

        def backend(request):
            stream = Stream([json.dumps(answer()).encode()], gate=gate)
            streams.append(stream)
            if len(streams) == 20:
                entered.set()
            return httpx.Response(200, stream=stream)

        async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as client:
            tasks = [
                asyncio.create_task(
                    api.query_biel_ai(
                        {"message": "question"}, {"project_slug": "docs"}, client=client
                    )
                )
                for _ in range(20)
            ]
            try:
                await asyncio.wait_for(entered.wait(), 1)
                self.assertEqual(len(streams), 20)
            finally:
                gate.set()
                results = await asyncio.gather(*tasks)
        self.assertTrue(all(not result[0]["isError"] for result in results))
        self.assertTrue(all(stream.closed for stream in streams))


class ToolAdmissionSecurityTest(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.requests = []

        def backend(request):
            self.requests.append(request)
            return httpx.Response(
                200,
                json=(
                    {"results": []}
                    if request.url.path.endswith("/search/")
                    else answer()
                ),
            )

        self.upstream = httpx.AsyncClient(transport=httpx.MockTransport(backend))
        self.manager = SessionManager()
        self.context = RequestContext(
            defaults={
                "project_slug": "docs",
                "api_key": "",
                "base_url": "https://app.biel.ai",
            },
            conversations=self.manager,
        )
        self.token = current_request.set(self.context)

    async def asyncTearDown(self):
        current_request.reset(self.token)
        await self.upstream.aclose()

    async def test_default_sdk_accepts_previous_lengths_without_new_schema_caps(self):
        server = create_server(client=self.upstream)
        async with Client(server) as client:
            for tool, arguments in (
                ("biel_ai", {"message": "m" * 10001}),
                ("biel_search", {"query": "q" * 4001}),
                ("biel_ai", {"message": "question", "metadata": "d" * 8193}),
            ):
                result = await client.call_tool(tool, arguments)
                self.assertFalse(result.is_error, result)
        tools = await server.list_tools()
        for tool in tools:
            for field in ("message", "query", "metadata", "domain", "api_key"):
                if field in tool.input_schema["properties"]:
                    self.assertNotIn(
                        "maxLength", tool.input_schema["properties"][field]
                    )
        self.assertEqual(len(self.requests), 3)

    async def test_sdk_bounds_and_full_storage_reject_before_generation(self):
        async with Client(
            create_server(client=self.upstream, upstream_budget=api.UpstreamBudget())
        ) as client:
            for tool, arguments in (
                ("biel_ai", {"message": "x" * 10001}),
                ("biel_search", {"query": "x" * 4001}),
                ("biel_ai", {"message": "question", "metadata": "x" * 8193}),
            ):
                result = await client.call_tool(tool, arguments)
                self.assertTrue(result.is_error)
            store = InMemorySessionStore(limits=replace(SessionLimits(), max_records=1))
            self.context.conversations = SessionManager(store=store)
            await self.context.conversations.create_session("docs")
            result = await client.call_tool("biel_ai", {"message": "question"})
            self.assertTrue(result.is_error)
        self.assertEqual(self.requests, [])

    async def test_public_stateless_auth_handoff_stays_bound_to_the_same_key(self):
        async with Client(create_server(client=self.upstream)) as client:
            first = await client.call_tool(
                "biel_ai", {"message": "question", "api_key": "key-a"}
            )
            self.assertFalse(first.is_error, first)
            identifier = first.structured_content["conversation_id"]
            count = len(self.requests)
            refused = await client.call_tool(
                "biel_ai",
                {"message": "next", "conversation_id": identifier, "api_key": "key-b"},
            )
            self.assertTrue(refused.is_error)
            self.assertEqual(len(self.requests), count)
            valid = await client.call_tool(
                "biel_ai",
                {"message": "next", "conversation_id": identifier, "api_key": "key-a"},
            )
            self.assertFalse(valid.is_error)
            self.assertEqual(
                self.requests[-1].headers["Authorization"], "Api-Key key-a"
            )

    async def test_legacy_tools_preserve_explicit_key_on_public_and_private_connections(
        self,
    ):
        for captured_key in ("", "key-a"):
            self.context.defaults["api_key"] = captured_key
            self.context.sessions = SessionManager(kind="transport")
            self.context.session_id = await self.context.sessions.create_session(
                "docs", api_key=captured_key
            )
            async with Client(create_server(client=self.upstream)) as client:
                for name, arguments in (
                    ("biel_ai", {"message": "question", "api_key": "key-b"}),
                    ("biel_search", {"query": "question", "api_key": "key-b"}),
                ):
                    result = await client.call_tool(name, arguments)
                    self.assertFalse(result.is_error, result)
                    self.assertEqual(
                        self.requests[-1].headers["Authorization"], "Api-Key key-b"
                    )
            record = await self.context.sessions.get_session(self.context.session_id)
            self.assertEqual(record["api_key"], captured_key)
            self.assertEqual(record["chat_uuid"], "chat")
            self.assertEqual(record["restore_token"], "capability")
        self.assertEqual(len(self.requests), 4)
