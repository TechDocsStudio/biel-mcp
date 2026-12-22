import asyncio
import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import ClassVar
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

import httpx

from biel_mcp.server import (
    API_READ_TIMEOUT_SECONDS,
    CLIENT_IDENTITY_MAX_LENGTH,
    REQUEST_TIMEOUT,
    InMemorySessionStore,
    MCPLogFormatter,
    SessionManager,
    chat_recovery_hint,
    create_server,
    extract_client_info,
    format_biel_response,
    format_search_response,
    header_safe,
    normalize_base_url,
    query_biel_ai,
    query_biel_search,
    resolve_base_url,
    validate_biel_request,
)

TOOLS = [
    tool.model_dump(by_alias=True) for tool in asyncio.run(create_server().list_tools())
]


class RecordingClient:
    """Stands in for ``httpx.AsyncClient``, capturing what would be relayed."""

    calls: ClassVar[list[dict]] = []

    @asynccontextmanager
    async def stream(
        self, method, url, *, json=None, params=None, headers=None, **kwargs
    ):
        if method == "POST":
            type(self).calls.append({"url": url, "json": json, "headers": headers})
            data = {
                "chat_uuid": "chat-1",
                "restore_token": "restore-1",
                "ai_message": {"message": "an answer", "sources": []},
            }
        else:
            type(self).calls.append({"url": url, "params": params, "headers": headers})
            data = {
                "results": [
                    {
                        "title": "Setup",
                        "url": "https://docs.example.com/setup",
                        "fragment": "Install the SDK.",
                    }
                ]
            }
        yield httpx.Response(200, json=data)


class ConfigurationTest(TestCase):
    def test_tools_separate_generated_answers_search_and_document_reads(self):
        self.assertEqual(
            [tool["name"] for tool in TOOLS],
            ["biel_ai", "biel_search", "biel_get_document"],
        )
        properties = TOOLS[0]["inputSchema"]["properties"]
        self.assertNotIn("mode", properties)
        self.assertNotIn("limit", properties)
        self.assertEqual(TOOLS[0]["inputSchema"]["required"], ["message"])
        self.assertEqual(TOOLS[1]["inputSchema"]["required"], ["query"])
        self.assertIn("hybrid", TOOLS[1]["description"])
        self.assertIn("biel_get_document", TOOLS[1]["description"])

    def test_search_format_bounds_results_and_reports_empty_matches(self):
        data = {
            "results": [
                {
                    "title": f"Result {n}",
                    "url": f"https://example.com/{n}",
                    "fragment": f"Snippet {n}",
                }
                for n in range(6)
            ]
        }
        text = format_search_response(data, 2)
        self.assertIn("showing 2 of 6", text)
        self.assertIn("Snippet 1", text)
        self.assertIn("https://example.com/1", text)
        self.assertNotIn("Snippet 2", text)
        self.assertIn(
            "No matching documentation", format_search_response({"results": []})
        )

    def test_search_metadata_omits_internal_and_nested_fields(self):
        data = {
            "results": [
                {
                    "title": "Issue",
                    "metadata": {
                        "github_merged": False,
                        "github_thread_number": 123,
                        "github_repository_id": "private-id",
                        "filename": {"private": "storage-key"},
                    },
                },
                {"title": "Video", "start_ms": 0, "end_ms": 10500},
                {"title": "Legacy result", "content": "Older content"},
            ]
        }
        text = format_search_response(data, include_metadata=True)
        self.assertIn('"github_merged": false', text)
        self.assertIn('"github_thread_number": 123', text)
        self.assertIn('"start_ms": 0', text)
        self.assertIn("Older content", text)
        self.assertNotIn("private", text)
        self.assertNotIn("storage-key", text)
        self.assertNotIn("Metadata:", format_search_response(data))

    def test_document_search_returns_full_text_and_citable_location(self):
        text = format_search_response(
            {
                "results": [
                    {
                        "title": "manual.pdf",
                        "source_type": "file",
                        "url": None,
                        "page": 3,
                        "sheet": "Revenue",
                        "fragment": "preview",
                        "content": "The full instructions used to answer the question.",
                    }
                ]
            }
        )
        self.assertIn("manual.pdf (file)", text)
        self.assertIn("page 3", text)
        self.assertIn("sheet Revenue", text)
        self.assertIn("The full instructions", text)
        self.assertNotIn("URL:", text)

    def test_standalone_logs_preserve_safe_upstream_diagnostics(self):
        record = logging.makeLogRecord(
            {
                "msg": "MCP upstream request completed",
                "levelname": "ERROR",
                "event": "mcp.upstream_completed",
                "upstream_status": 404,
                "duration_ms": 27,
                "upstream_request_id": "request-1",
                "restore_token": "private-token",
                "chat_uuid": "private-chat",
            }
        )
        data = json.loads(MCPLogFormatter().format(record))
        self.assertEqual(data["duration_ms"], 27)
        self.assertEqual(data["upstream_status"], 404)
        self.assertEqual(data["upstream_request_id"], "request-1")
        self.assertNotIn("private", json.dumps(data))

    def test_read_timeout_has_headroom_without_lengthening_connection_waits(self):
        self.assertEqual(REQUEST_TIMEOUT.read, 600)
        self.assertEqual(REQUEST_TIMEOUT.connect, 5)
        self.assertEqual(REQUEST_TIMEOUT.write, 10)
        self.assertEqual(REQUEST_TIMEOUT.pool, 5)

    def test_tool_does_not_advertise_unsecured_manual_continuation(self):
        self.assertNotIn("chat_uuid", TOOLS[0]["inputSchema"]["properties"])
        answer = format_biel_response(
            {"chat_uuid": "chat-1", "ai_message": {"message": "answer"}}
        )
        self.assertNotIn("chat-1", answer)

    def test_normalize_base_url_strips_whitespace_and_trailing_slash(self):
        self.assertEqual(
            normalize_base_url(" https://app.biel.ai/ "), "https://app.biel.ai"
        )

    def test_requested_base_url_must_be_allowed(self):
        allowed = frozenset({"https://app.biel.ai"})

        self.assertEqual(
            resolve_base_url(
                "https://app.biel.ai/", allowed, "https://default.example"
            ),
            "https://app.biel.ai",
        )
        self.assertIsNone(
            resolve_base_url(
                "https://untrusted.example", allowed, "https://default.example"
            )
        )

    def test_project_slug_cannot_reshape_the_api_path(self):
        self.assertEqual(
            validate_biel_request({"message": "hello", "project_slug": "../admin"}),
            "Invalid project slug",
        )


class SessionManagerTest(IsolatedAsyncioTestCase):
    async def test_slow_response_retains_credentials_for_the_next_question(self):
        store = InMemorySessionStore()
        sessions = SessionManager(store=store)
        session_id = await sessions.create_session(project_slug="docs")
        store.sessions[sessions.storage_key(session_id)]["last_active"] = (
            datetime.now() - timedelta(seconds=API_READ_TIMEOUT_SECONDS - 1)
        )

        await sessions.cleanup_expired_sessions()
        credentials = await sessions.record_chat_credentials(
            session_id, "chat-1", "restore-1"
        )
        session = await sessions.get_session(session_id)

        self.assertEqual(credentials, ("chat-1", "restore-1"))
        self.assertIsNotNone(session)
        self.assertEqual(session["chat_uuid"], "chat-1")
        self.assertEqual(session["restore_token"], "restore-1")

    async def test_session_roundtrip(self):
        sessions = SessionManager()
        session_id = await sessions.create_session(project_slug="docs")

        session = await sessions.get_session(session_id)

        self.assertEqual(session["project_slug"], "docs")


class HeaderSafeTest(TestCase):
    def test_plain_value_survives(self):
        self.assertEqual(header_safe("claude-code"), "claude-code")

    def test_newlines_cannot_smuggle_a_second_header(self):
        """The failure this exists to prevent: a client naming itself such that
        the relayed request grows headers of its own."""
        self.assertEqual(
            header_safe("evil\r\nX-Client-IP: 10.0.0.1"), "evil X-Client-IP: 10.0.0.1"
        )

    def test_non_latin1_is_dropped_rather_than_failing_the_query(self):
        self.assertEqual(header_safe("cursor✨"), "cursor")

    def test_value_is_capped(self):
        self.assertEqual(len(header_safe("x" * 500)), CLIENT_IDENTITY_MAX_LENGTH)

    def test_non_strings_are_no_identity_at_all(self):
        for value in (None, 42, {"name": "x"}, ["x"]):
            with self.subTest(value=value):
                self.assertEqual(header_safe(value), "")


class ExtractClientInfoTest(TestCase):
    def test_reads_the_handshakes_name_and_version(self):
        self.assertEqual(
            extract_client_info(
                {"params": {"clientInfo": {"name": "claude-code", "version": "2.1"}}}
            ),
            ("claude-code", "2.1"),
        )

    def test_sanitizes_what_it_reads(self):
        self.assertEqual(
            extract_client_info({"params": {"clientInfo": {"name": "a\nb"}}}),
            ("a b", ""),
        )

    def test_a_handshake_without_client_info_names_nobody(self):
        for data in (
            {},
            {"params": {}},
            {"params": None},
            {"params": {"clientInfo": None}},
            {"params": {"clientInfo": "claude-code"}},
            None,
        ):
            with self.subTest(data=data):
                self.assertEqual(extract_client_info(data), ("", ""))


class SessionClientIdentityTest(IsolatedAsyncioTestCase):
    def setUp(self):
        self.manager = SessionManager()

    async def test_identity_given_at_creation_is_readable_back(self):
        session_id = await self.manager.create_session(
            project_slug="abc123", client_name="claude-code", client_version="2.1"
        )

        session = await self.manager.get_session(session_id)

        self.assertEqual(session["client_name"], "claude-code")
        self.assertEqual(session["client_version"], "2.1")

    async def test_a_session_created_without_a_handshake_names_nobody(self):
        session_id = await self.manager.create_session(project_slug="abc123")

        session = await self.manager.get_session(session_id)

        self.assertEqual(session["client_name"], "")
        self.assertEqual(session["client_version"], "")

    async def test_reinitializing_attaches_identity_to_a_live_session(self):
        session_id = await self.manager.create_session(project_slug="abc123")

        await self.manager.record_client_info(session_id, "copilot", "1.4")

        session = await self.manager.get_session(session_id)
        self.assertEqual(session["client_name"], "copilot")
        self.assertEqual(session["client_version"], "1.4")

    async def test_recording_identity_leaves_the_conversation_threaded(self):
        """A whole-record write at initialize must not drop the ``chat_uuid``
        a tool call already claimed."""
        session_id = await self.manager.create_session(project_slug="abc123")
        await self.manager.record_chat_credentials(session_id, "chat-1", "restore-1")

        await self.manager.record_client_info(session_id, "copilot", "1.4")

        session = await self.manager.get_session(session_id)
        self.assertEqual(session["chat_uuid"], "chat-1")
        self.assertEqual(session["restore_token"], "restore-1")

    async def test_an_anonymous_handshake_does_not_erase_a_known_client(self):
        session_id = await self.manager.create_session(
            project_slug="abc123", client_name="claude-code", client_version="2.1"
        )

        await self.manager.record_client_info(session_id, "", "")

        session = await self.manager.get_session(session_id)
        self.assertEqual(session["client_name"], "claude-code")

    async def test_an_unchanged_identity_is_not_written_back(self):
        store = InMemorySessionStore()
        manager = SessionManager(store=store)
        session_id = await manager.create_session(
            project_slug="abc123", client_name="claude-code", client_version="2.1"
        )
        with patch.object(
            store, "set", side_effect=AssertionError("rewrote an unchanged record")
        ):
            await manager.record_client_info(session_id, "claude-code", "2.1")

    async def test_recording_against_an_unknown_session_records_nothing(self):
        await self.manager.record_client_info("nope", "claude-code", "2.1")

        self.assertIsNone(await self.manager.get_session("nope"))


class RelayedHeadersTest(IsolatedAsyncioTestCase):
    def setUp(self):
        RecordingClient.calls = []
        self.upstream = RecordingClient()

    async def relay(self, defaults):
        await query_biel_ai(
            {"message": "hi", "project_slug": "abc123", "mode": "answer"},
            {"base_url": "https://app.biel.ai", **defaults},
            client=self.upstream,
        )
        return RecordingClient.calls[-1]["headers"]

    async def test_handshake_identity_labels_the_query(self):
        headers = await self.relay(
            {"client_name": "claude-code", "client_version": "2.1"}
        )

        self.assertEqual(headers["X-MCP-Client-Name"], "claude-code")
        self.assertEqual(headers["X-MCP-Client-Version"], "2.1")

    async def test_user_agent_travels_as_the_fallback_signal(self):
        headers = await self.relay({"user_agent": "node/20"})

        self.assertEqual(headers["X-MCP-Client-UA"], "node/20")

    async def test_absent_identity_sends_no_empty_headers(self):
        headers = await self.relay({})

        for header in (
            "X-MCP-Client-Name",
            "X-MCP-Client-Version",
            "X-MCP-Client-UA",
        ):
            with self.subTest(header=header):
                self.assertNotIn(header, headers)

    async def test_the_relay_still_declares_itself_as_mcp(self):
        headers = await self.relay({"client_name": "claude-code"})

        self.assertEqual(headers["X-Biel-Source"], "mcp")

    async def test_session_restore_capability_authorizes_the_matching_chat(self):
        headers = await self.relay(
            {"chat_uuid": "chat-1", "restore_token": "restore-1"}
        )

        self.assertEqual(headers["X-Chat-Restore-Token"], "restore-1")
        self.assertEqual(RecordingClient.calls[-1]["json"]["chat_uuid"], "chat-1")

    async def test_uuid_only_session_requires_explicit_reconnection(self):
        result, chat, token = await query_biel_ai(
            {"message": "hi", "project_slug": "abc123", "mode": "answer"},
            {"chat_uuid": "legacy-chat"},
            client=self.upstream,
        )
        self.assertTrue(result["isError"])
        self.assertEqual(RecordingClient.calls, [])
        self.assertIsNone(chat)
        self.assertIsNone(token)

    async def test_capability_is_not_relayed_for_a_caller_supplied_chat(self):
        result, _, _ = await query_biel_ai(
            {
                "message": "hi",
                "mode": "answer",
                "project_slug": "abc123",
                "chat_uuid": "other-chat",
            },
            {
                "base_url": "https://app.biel.ai",
                "chat_uuid": "chat-1",
                "restore_token": "restore-1",
            },
            client=self.upstream,
        )

        self.assertTrue(result["isError"])
        self.assertEqual(RecordingClient.calls, [])

    async def test_matching_explicit_uuid_keeps_existing_clients_authorized(self):
        result, _, _ = await query_biel_ai(
            {
                "message": "hi",
                "project_slug": "abc123",
                "chat_uuid": "chat-1",
                "mode": "answer",
            },
            {"chat_uuid": "chat-1", "restore_token": "restore-1"},
            client=self.upstream,
        )
        self.assertFalse(result["isError"])
        self.assertEqual(
            RecordingClient.calls[-1]["headers"]["X-Chat-Restore-Token"], "restore-1"
        )


class SearchModeTest(IsolatedAsyncioTestCase):
    async def test_existing_biel_ai_arguments_still_generate_an_answer(self):
        RecordingClient.calls = []
        result, chat, token = await query_biel_ai(
            {"message": "SDK auth"}, {"project_slug": "docs"}, client=RecordingClient()
        )
        self.assertFalse(result["isError"])
        self.assertEqual(chat, "chat-1")
        self.assertEqual(token, "restore-1")
        self.assertIn("Biel.ai responds", result["content"][0]["text"])
        self.assertIn("json", RecordingClient.calls[0])

    async def test_tool_arguments_cannot_switch_biel_ai_to_retrieval(self):
        for mode in ("search", "get"):
            RecordingClient.calls = []
            with self.subTest(mode=mode):
                result, chat, _ = await query_biel_ai(
                    {"message": "SDK auth", "mode": mode},
                    {"project_slug": "docs"},
                    client=RecordingClient(),
                )
            self.assertFalse(result["isError"])
            self.assertEqual(chat, "chat-1")
            self.assertIn("json", RecordingClient.calls[0])

    async def test_search_uses_get_with_project_credentials_without_chat_capabilities(
        self,
    ):
        RecordingClient.calls = []
        result, chat, token = await query_biel_search(
            {"query": "SDK auth", "mode": "answer", "limit": 2},
            {
                "project_slug": "docs",
                "api_key": "private-key",
                "domain": "https://docs.example.com",
                "chat_uuid": "old-chat",
            },
            client=RecordingClient(),
        )
        self.assertFalse(result["isError"])
        self.assertIsNone(chat)
        self.assertIsNone(token)
        request = RecordingClient.calls[0]
        self.assertTrue(request["url"].endswith("/projects/docs/search/"))
        self.assertEqual(
            request["params"],
            {
                "q": "SDK auth",
                "url": "https://docs.example.com",
                "source_types": "all",
                "search_type": "hybrid",
            },
        )
        self.assertEqual(request["headers"]["Authorization"], "Api-Key private-key")
        self.assertEqual(request["headers"]["X-Biel-Source"], "mcp")
        self.assertNotIn("X-Chat-Restore-Token", request["headers"])

    async def test_invalid_query_or_search_limit_fails_before_any_api_call(self):
        RecordingClient.calls = []
        for options in (
            {"query": ""},
            {"query": None},
            {"query": 1},
            {"limit": 0},
            {"limit": 21},
            {"limit": True},
            {"limit": "5"},
        ):
            with self.subTest(options=options):
                result, _, _ = await query_biel_search(
                    {"query": "setup", "project_slug": "docs", **options},
                    client=RecordingClient(),
                )
            self.assertTrue(result["isError"])
        self.assertEqual(RecordingClient.calls, [])


class UpstreamFailuresTest(IsolatedAsyncioTestCase):
    async def query(self, transport, mode="answer"):
        async with httpx.AsyncClient(transport=transport) as client:
            if mode == "search":
                return await query_biel_search(
                    {"query": "private question", "project_slug": "docs"}, client=client
                )
            return await query_biel_ai(
                {"message": "private question", "project_slug": "docs"}, client=client
            )

    async def test_search_errors_never_retry_as_an_unfiltered_search_or_chat(self):
        for status, code, hint in (
            (400, "invalid_filters", "Invalid search filters"),
            (409, "filters_unavailable", "Refresh sources"),
            (409, "ambiguous_match", "more specific source"),
            (405, None, "does not support"),
        ):
            with self.subTest(code=code):
                requests = []

                def fail(request):
                    requests.append(request)
                    return httpx.Response(
                        status, json={"code": code, "error": "private-detail"}
                    )

                async with httpx.AsyncClient(
                    transport=httpx.MockTransport(fail)
                ) as client:
                    result, _, _ = await query_biel_search(
                        {
                            "query": "*",
                            "project_slug": "docs",
                            "filters": {"github_thread_number": 123},
                        },
                        client=client,
                    )
                self.assertTrue(result["isError"])
                self.assertIn(hint, result["content"][0]["text"])
                self.assertNotIn("private-detail", str(result))
                self.assertEqual(len(requests), 1)
                self.assertEqual(requests[0].method, "POST")
                self.assertTrue(requests[0].url.path.endswith("/search/"))

    async def test_search_http_errors_and_timeouts_are_marked_as_tool_failures(self):
        for code in (403, 404, 429, 500):
            with self.subTest(code=code):
                result, _, _ = await self.query(
                    httpx.MockTransport(
                        lambda request, status=code: httpx.Response(
                            status, text="private-detail"
                        )
                    ),
                    mode="search",
                )
                self.assertTrue(result["isError"])
                self.assertNotIn("private-detail", str(result))
        with self.assertLogs("biel-mcp", level="ERROR") as captured:
            result, _, _ = await self.query(
                httpx.MockTransport(raise_read_timeout), mode="search"
            )
        self.assertTrue(result["isError"])
        self.assertEqual(captured.records[-1].mode, "search")
        self.assertEqual(captured.records[-1].error_kind, "timeout")

    async def test_malformed_search_payload_is_not_presented_as_a_successful_answer(
        self,
    ):
        result, _, _ = await self.query(
            httpx.MockTransport(
                lambda request: httpx.Response(
                    200, json={"ai_message": {"message": "wrong-contract"}}
                )
            ),
            mode="search",
        )
        self.assertTrue(result["isError"])
        self.assertNotIn("wrong-contract", str(result))

    async def test_http_errors_are_tool_errors_and_do_not_echo_backend_payloads(self):
        for status in (403, 404, 429, 500):
            with self.subTest(status=status):
                transport = httpx.MockTransport(
                    lambda request, code=status: httpx.Response(
                        code,
                        text="secret-backend-payload",
                        headers={"x-request-id": "upstream-id"},
                    )
                )
                with self.assertLogs("biel-mcp", level="ERROR") as captured:
                    result, chat, token = await self.query(transport)
                self.assertTrue(result["isError"])
                self.assertIsNone(chat)
                self.assertIsNone(token)
                self.assertNotIn("secret-backend-payload", str(result))
                self.assertNotIn("private question", str(captured.output))
                record = captured.records[-1]
                self.assertEqual(record.upstream_status, status)
                self.assertEqual(record.upstream_request_id, "upstream-id")
                self.assertEqual(record.error_kind, "upstream_error")
                self.assertGreaterEqual(record.duration_ms, 0)

    async def test_read_timeout_is_reported_separately_from_http_rejections(self):
        with self.assertLogs("biel-mcp", level="ERROR") as captured:
            result, _, _ = await self.query(httpx.MockTransport(raise_read_timeout))
        self.assertTrue(result["isError"])
        self.assertEqual(captured.records[-1].error_kind, "timeout")
        self.assertIsNone(captured.records[-1].upstream_status)
        self.assertNotIn("secret-backend-payload", str(result))


def raise_read_timeout(request):
    raise httpx.ReadTimeout("secret-backend-payload")


class IncompleteAnswerTest(TestCase):
    def test_output_limit_is_visible_without_exposing_the_restore_token(self):
        result = format_biel_response(
            {
                "restore_token": "private-capability",
                "ai_message": {
                    "message": "Partial",
                    "incomplete": True,
                    "generation_metadata": {
                        "stop_reason": "max_tokens",
                        "continuation_count": 2,
                    },
                },
            }
        )
        self.assertIn("Partial", result)
        self.assertIn("Incomplete answer", result)
        self.assertIn("output limit", result)
        self.assertNotIn("private-capability", result)

    def test_other_incomplete_reasons_are_not_reported_as_output_limits(self):
        result = format_biel_response(
            {
                "ai_message": {
                    "message": "Partial",
                    "incomplete": True,
                    "generation_metadata": {"stop_reason": "context_limit"},
                }
            }
        )
        self.assertIn("Incomplete answer", result)
        self.assertNotIn("output limit", result)

    def test_legacy_complete_answers_do_not_acquire_a_warning(self):
        self.assertNotIn(
            "Incomplete answer",
            format_biel_response({"ai_message": {"message": "Complete"}}),
        )


class ChatRecoveryHintTest(TestCase):
    def test_known_public_error_codes_have_a_useful_explanation(self):
        for code in (
            "context_limit",
            "message_too_long",
            "output_limit",
            "generation_busy",
        ):
            response = httpx.Response(
                400 if code != "generation_busy" else 409,
                json={"code": code, "error": "secret-backend-payload"},
            )
            hint = chat_recovery_hint(response)
            self.assertTrue(hint)
            self.assertNotIn("secret-backend-payload", hint)

    def test_unknown_and_malformed_errors_never_echo_payloads(self):
        for body in (
            {"code": "unknown", "error": "private"},
            ["private"],
            {"code": ["private"]},
        ):
            self.assertEqual(chat_recovery_hint(httpx.Response(400, json=body)), "")
        self.assertEqual(
            chat_recovery_hint(httpx.Response(500, json={"code": "context_limit"})), ""
        )


class CompactionRecoveryHintTest(TestCase):
    def test_compaction_failure_retries_in_the_same_chat_without_echoing_provider_data(
        self,
    ):
        hint = chat_recovery_hint(
            httpx.Response(
                503,
                json={"code": "compaction_failed", "error": "private-provider-payload"},
            )
        )
        self.assertIn("Retry in this chat", hint)
        self.assertNotIn("private-provider-payload", hint)

    def test_context_recovery_does_not_request_a_new_conversation(self):
        hint = chat_recovery_hint(httpx.Response(400, json={"code": "context_limit"}))
        self.assertIn("smaller section", hint)
        self.assertNotIn("new conversation", hint)
