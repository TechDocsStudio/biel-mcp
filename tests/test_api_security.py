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

    async def test_direct_api_bounds_and_key_override_reject_before_network(self):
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
                )
                self.assertTrue(result["isError"])
            result, _, _ = await api.query_biel_ai(
                {"message": "question", "api_key": "key-b"},
                {"project_slug": "docs", "api_key": "key-a"},
                client=client,
            )
            self.assertTrue(result["isError"])
        self.assertEqual(requests, [])


class ToolAdmissionSecurityTest(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.requests = []

        def backend(request):
            self.requests.append(request)
            return httpx.Response(200, json=answer())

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

    async def test_sdk_bounds_and_full_storage_reject_before_generation(self):
        async with Client(create_server(client=self.upstream)) as client:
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

    async def test_legacy_public_transport_cannot_store_private_credentials_under_a_public_authority(
        self,
    ):
        self.context.sessions = SessionManager(kind="transport")
        self.context.session_id = await self.context.sessions.create_session("docs")
        async with Client(create_server(client=self.upstream)) as client:
            result = await client.call_tool(
                "biel_ai", {"message": "question", "api_key": "private-key"}
            )
            self.assertTrue(result.is_error)
        self.assertEqual(self.requests, [])
