"""Atomic state budgets, indexed expiry and transport/conversation separation."""

import asyncio
from dataclasses import replace
from unittest import IsolatedAsyncioTestCase

from biel_mcp.config import SessionLimits
from biel_mcp.sessions import InMemorySessionStore, SessionCapacityError, SessionManager


class Clock:
    def __init__(self):
        self.value = 0

    def __call__(self):
        return self.value


class SessionSecurityTest(IsolatedAsyncioTestCase):
    async def test_namespaced_managers_cannot_read_or_delete_each_others_ids(self):
        store = InMemorySessionStore()
        transport = SessionManager(store=store, kind="transport")
        conversations = SessionManager(store=store, kind="conversation")
        identifier = await conversations.create_session("docs", api_key="private")
        self.assertIsNone(await transport.get_session(identifier))
        self.assertFalse(await transport.delete_session(identifier))
        self.assertEqual(
            (await conversations.get_session(identifier))["api_key"], "private"
        )
        self.assertEqual(
            await transport.record_chat_credentials(identifier, "chat", "token"),
            ("", ""),
        )

    async def test_record_kind_and_schema_are_checked_even_in_the_correct_namespace(
        self,
    ):
        store = InMemorySessionStore()
        manager = SessionManager(store=store, kind="transport")
        identifier = await manager.create_session("docs")
        key = manager.storage_key(identifier)
        store.sessions[key]["record_kind"] = "conversation"
        self.assertIsNone(await manager.get_session(identifier))
        store.sessions[key]["record_kind"] = "transport"
        store.sessions[key]["schema_version"] = 0
        self.assertIsNone(await manager.get_session(identifier))

    async def test_simultaneous_allocations_cannot_exceed_global_capacity(self):
        limits = replace(
            SessionLimits(), max_records=4, max_project_records=4, max_source_records=4
        )
        store = InMemorySessionStore(limits=limits)
        manager = SessionManager(store=store)
        outcomes = await asyncio.gather(
            *(manager.create_session("docs", source_id="peer") for _ in range(20)),
            return_exceptions=True,
        )
        self.assertEqual(sum(isinstance(value, str) for value in outcomes), 4)
        self.assertTrue(
            all(isinstance(value, (str, SessionCapacityError)) for value in outcomes)
        )
        self.assertEqual(len(store.sessions), 4)

    async def test_project_and_source_limits_cannot_be_bypassed_by_rotating_other_dimensions(
        self,
    ):
        store = InMemorySessionStore(
            limits=replace(SessionLimits(), max_project_records=2, max_source_records=2)
        )
        manager = SessionManager(store=store)
        await manager.create_session("project", source_id="a")
        await manager.create_session("project", source_id="b")
        with self.assertRaises(SessionCapacityError):
            await manager.create_session("project", source_id="c")
        await manager.create_session("other", source_id="a")
        with self.assertRaises(SessionCapacityError):
            await manager.create_session("third", source_id="a")
        self.assertEqual(len(store.sessions), 3)

    async def test_record_and_total_byte_caps_cover_credentials_and_updates(self):
        limits = replace(SessionLimits(), max_record_bytes=700, max_bytes=900)
        store = InMemorySessionStore(limits=limits)
        manager = SessionManager(store=store)
        identifier = await manager.create_session("docs")
        with self.assertRaises(SessionCapacityError):
            await manager.record_chat_credentials(identifier, "chat", "x" * 500)
        self.assertEqual((await manager.get_session(identifier))["chat_uuid"], "")
        with self.assertRaises(SessionCapacityError):
            await manager.create_session("docs", metadata="x" * 900)
        with self.assertRaises(SessionCapacityError):
            await manager.create_session("docs", metadata="x" * 300)
        self.assertLessEqual(store._bytes, limits.max_bytes)

    async def test_expiry_indexes_stay_bounded_during_repeated_reads_and_reclaim_counters(
        self,
    ):
        clock = Clock()
        limits = replace(
            SessionLimits(), idle_timeout=10, max_lifetime=25, max_records=2
        )
        store = InMemorySessionStore(limits=limits, clock=clock)
        manager = SessionManager(store=store)
        identifier = await manager.create_session("docs")
        for _ in range(1000):
            self.assertIsNotNone(await manager.get_session(identifier))
        self.assertEqual((len(store._idle), len(store._absolute)), (1, 1))
        clock.value = 9
        await manager.get_session(identifier)
        clock.value = 18
        await manager.get_session(identifier)
        clock.value = 26
        self.assertIsNone(await manager.get_session(identifier))
        self.assertEqual(
            (
                len(store.sessions),
                store._bytes,
                len(store._project_counts),
                len(store._source_counts),
            ),
            (0, 0, 0, 0),
        )
        await manager.create_session("docs")
        clock.value = 37
        await manager.cleanup_expired_sessions()
        self.assertEqual(store.sessions, {})

    async def test_cleanup_never_scans_live_session_values(self):
        class IndexedOnly(dict):
            def items(self):
                raise AssertionError("Full record scan")

            def values(self):
                raise AssertionError("Full record scan")

        store = InMemorySessionStore()
        manager = SessionManager(store=store)
        await manager.create_session("docs")
        store.sessions = IndexedOnly(store.sessions)
        await manager.cleanup_expired_sessions()
        self.assertEqual(len(store.sessions), 1)

    async def test_reads_cannot_mutate_stored_credentials_or_budget_metadata(self):
        store = InMemorySessionStore()
        manager = SessionManager(store=store)
        identifier = await manager.create_session("docs", api_key="key-a")
        record = await manager.get_session(identifier)
        record.update(api_key="key-b", source_id="another")
        retained = await manager.get_session(identifier)
        self.assertEqual((retained["api_key"], retained["source_id"]), ("key-a", ""))

    async def test_injected_unbounded_store_fails_closed_before_any_write(self):
        class LegacyStore:
            async def set(self, *args):
                raise AssertionError("Unbounded store was used")

        with self.assertRaisesRegex(ValueError, "bounded admission"):
            SessionManager(store=LegacyStore())

    async def test_authority_cannot_be_changed_by_record_update(self):
        store = InMemorySessionStore()
        manager = SessionManager(store=store)
        identifier = await manager.create_session("docs", api_key="key-a")
        record = await manager.get_session(identifier)
        record["api_key"] = "key-b"
        with self.assertRaises(SessionCapacityError):
            await store.set_bounded(manager.storage_key(identifier), record)
        self.assertEqual((await manager.get_session(identifier))["api_key"], "key-a")
