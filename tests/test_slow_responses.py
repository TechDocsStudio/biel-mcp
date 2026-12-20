"""Slow tool calls keep their client connected until the result is ready."""

import asyncio
import json
from unittest import IsolatedAsyncioTestCase

import httpx
import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from test_http import HTTPFixture, call, initialize

from biel_mcp.slow_responses import SlowResponse

INTERVAL = 0.02
DELAY = 0.15


def messages(response):
    return [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]


class SlowToolCallTest(HTTPFixture):
    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.delay = DELAY

        async def slow_backend(request):
            await asyncio.sleep(self.delay)
            return self.backend(request)

        self.upstream = await self.stack.enter_async_context(
            httpx.AsyncClient(transport=httpx.MockTransport(slow_backend))
        )
        self.app = await self.new_app(heartbeat_interval=INTERVAL)
        self.client = await self.http(self.app)

    def ask(self, **meta):
        body = call(message="question")
        return {**body, "params": {**body["params"], "_meta": meta}}

    async def test_slow_answer_reports_progress_before_its_result(self):
        _, headers = await self.established()
        response = await self.client.post(
            "/mcp/docs", json=self.ask(progressToken="token-1"), headers=headers
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "text/event-stream")
        *progress, result = messages(response)
        self.assertGreater(len(progress), 1)
        self.assertEqual(
            [item["params"]["progress"] for item in progress],
            list(range(1, len(progress) + 1)),
        )
        self.assertEqual(
            {item["params"]["progressToken"] for item in progress}, {"token-1"}
        )
        self.assertEqual(result["id"], 2)
        self.assertIn("answer", result["result"]["content"][0]["text"])

    async def test_without_a_token_heartbeats_are_comments(self):
        _, headers = await self.established()
        response = await self.client.post("/mcp/docs", json=self.ask(), headers=headers)
        self.assertTrue(response.text.startswith(": waiting"))
        self.assertEqual([item["id"] for item in messages(response)], [2])

    async def test_fast_answer_stays_json(self):
        self.delay = 0
        _, headers = await self.established()
        response = await self.client.post(
            "/mcp/docs", json=self.ask(progressToken=1), headers=headers
        )
        self.assertEqual(response.headers["content-type"], "application/json")

    async def test_client_that_only_accepts_json_gets_json(self):
        _, headers = await self.established()
        response = await self.client.post(
            "/mcp/docs",
            json=self.ask(progressToken=1),
            headers={**headers, "Accept": "application/json"},
        )
        self.assertEqual(response.headers["content-type"], "application/json")
        self.assertEqual(response.json()["id"], 2)

    async def test_slow_initialize_keeps_its_session_header(self):
        create = self.app.state.session_manager.create_session

        async def slow_create(**kwargs):
            await asyncio.sleep(DELAY)
            return await create(**kwargs)

        self.app.state.session_manager.create_session = slow_create
        response = await self.client.post("/mcp/docs", json=initialize())
        self.assertEqual(response.headers["content-type"], "application/json")
        self.assertIn("MCP-Session-Id", response.headers)

    async def test_modern_sdk_client_receives_progress_and_the_answer(self):
        seen = []

        async def on_progress(progress, total, message):
            seen.append(progress)

        async with httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=self.app)
        ) as http:
            transport = streamable_http_client(
                "http://testserver/mcp/docs", http_client=http
            )
            async with Client(transport) as client:
                result = await client.call_tool(
                    "biel_ai", {"message": "question"}, progress_callback=on_progress
                )
        self.assertGreater(len(seen), 1)
        self.assertIn("answer", result.content[0].text)
        self.assertIn("answer", result.structured_content["answer"])


class SlowResponseOrderTest(IsolatedAsyncioTestCase):
    async def test_result_waits_for_a_heartbeat_that_is_still_being_sent(self):
        sent, blocked, release = [], asyncio.Event(), asyncio.Event()

        async def send(message):
            if message["type"] == "http.response.start":
                blocked.set()
                await release.wait()
            sent.append(message)

        async def app(scope, receive, send):
            await blocked.wait()
            asyncio.get_running_loop().call_later(INTERVAL, release.set)
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"{}"})

        scope = {"biel_mcp_progress_token": None}
        await SlowResponse(scope=scope, send=send, interval=INTERVAL).run(app, None)
        self.assertEqual(sent[0]["type"], "http.response.start")
        self.assertEqual(
            [message.get("more_body") for message in sent[1:]], [True, False]
        )
        self.assertIn(b"data: {}", sent[-1]["body"])
