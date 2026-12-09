"""Atomic state budgets, indexed expiry and transport/conversation separation."""

import asyncio
import copy
import time
import uuid
from dataclasses import replace
from datetime import datetime, timedelta
from unittest import IsolatedAsyncioTestCase

from biel_mcp.config import SESSION_TIMEOUT, SessionLimits
from biel_mcp.sessions import (
    InMemorySessionStore,
    SessionCapacityError,
    SessionManager,
    restore_token_issued_at,
)


class Clock:
    def __init__(self):
        self.value = 0

    def __call__(self):
        return self.value


class FakeCache:
    """Serialization boundary used by the legacy Django cache adapter."""

    def __init__(self):
        self.records = {}
        self.writes = 0
        self.locks = {}

    async def aget(self, key):
        await asyncio.sleep(0)
        return copy.deepcopy(self.records.get(key))

    async def aset(self, key, value):
        await asyncio.sleep(0)
        self.records[key] = copy.deepcopy(value)
        self.writes += 1

    async def adelete(self, key):
        return self.records.pop(key, None) is not None

    async def atouch(self, key):
        return key in self.records


class LegacyCacheSessionStore:
    """Original six-method contract, raw UUIDs and a separate atomic chat pair."""

    def __init__(self, cache):
        self.cache = cache

    def key(self, identifier, *, chat=False):
        # Django's adapter rejects a namespaced session ID before cache lookup.
        if str(uuid.UUID(identifier)) != identifier:
            raise AssertionError("Expected the original raw session UUID")
        return f"mcp-session{'-chat' if chat else ''}:{identifier}"

    async def get(self, identifier):
        record = await self.cache.aget(self.key(identifier))
        if record is None:
            return None
        if record.pop("_expires_at", 0) <= time.time():
            await self.delete(identifier)
            return None
        pair = await self.cache.aget(self.key(identifier, chat=True))
        if pair:
            record.update(pair)
        return record

    async def set(self, identifier, record):
        current = await self.cache.aget(self.key(identifier)) or {}
        await self.cache.aset(
            self.key(identifier),
            {**record, "_expires_at": current.get("_expires_at", time.time() + 300)},
        )

    async def delete(self, identifier):
        await self.cache.adelete(self.key(identifier, chat=True))
        return await self.cache.adelete(self.key(identifier))

    async def touch(self, identifier):
        await self.cache.atouch(self.key(identifier))
        await self.cache.atouch(self.key(identifier, chat=True))

    async def claim_chat_credentials(self, identifier, chat_uuid, restore_token):
        key = self.key(identifier, chat=True)
        async with self.cache.locks.setdefault(key, asyncio.Lock()):
            current = await self.cache.aget(key)
            previous_time = restore_token_issued_at(
                (current or {}).get("restore_token", "")
            )
            candidate_time = restore_token_issued_at(restore_token)
            if current is None or (
                current["chat_uuid"] == chat_uuid
                and candidate_time is not None
                and (previous_time is None or candidate_time > previous_time)
            ):
                current = {"chat_uuid": chat_uuid, "restore_token": restore_token}
                await self.cache.aset(key, current)
            return current["chat_uuid"], current["restore_token"]

    async def purge_expired(self):
        pass  # The real Django cache owns TTL expiry.


class LegacySessionStoreCompatibilityTest(IsolatedAsyncioTestCase):
    async def test_unmodified_six_method_cache_contract_can_create_resume_and_delete(
        self,
    ):
        cache = FakeCache()
        store = LegacyCacheSessionStore(cache)
        first = SessionManager(store=store, kind="transport")
        second = SessionManager(store=LegacyCacheSessionStore(cache), kind="transport")

        identifier = await first.create_session("docs", api_key="key-a")
        self.assertIn(f"mcp-session:{identifier}", cache.records)
        self.assertEqual(second.storage_key(identifier), identifier)
        record = await second.get_session(identifier)
        self.assertEqual(record["api_key"], "key-a")
        self.assertNotIn("record_kind", record)
        self.assertNotIn("schema_version", record)
        self.assertNotIn("source_id", record)
        await second.record_client_info(identifier, "Editor", "1.0")
        self.assertEqual((await first.get_session(identifier))["client_name"], "Editor")
        self.assertTrue(await second.delete_session(identifier))
        self.assertIsNone(await first.get_session(identifier))

    async def test_previous_records_resume_without_new_schema_or_kind_fields(self):
        cache = FakeCache()
        store = LegacyCacheSessionStore(cache)
        identifier = str(uuid.uuid4())
        await store.set(
            identifier,
            {
                "id": identifier,
                "project_slug": "docs",
                "api_key": "key-a",
                "base_url": "https://app.biel.ai",
                "domain": "",
                "metadata": "",
                "client_name": "Old editor",
                "client_version": "1.0",
                "chat_uuid": "old-chat",
                "restore_token": "old-capability",
                "created_at": datetime.now(),
                "last_active": datetime.now(),
            },
        )
        manager = SessionManager(store=store, kind="transport")

        record = await manager.get_session(identifier)

        self.assertEqual(
            (record["chat_uuid"], record["restore_token"]),
            ("old-chat", "old-capability"),
        )
        self.assertNotIn("record_kind", record)
        self.assertNotIn("schema_version", record)
        self.assertNotIn("source_id", record)
        cache.records[store.key(identifier)]["_expires_at"] = 0
        self.assertIsNone(await manager.get_session(identifier))

    async def test_credentials_keep_atomic_first_pair_and_reads_do_not_write(self):
        cache = FakeCache()
        store = LegacyCacheSessionStore(cache)
        manager = SessionManager(store=store)
        other = SessionManager(store=LegacyCacheSessionStore(cache))
        identifier = await manager.create_session("docs", api_key="key-a")
        outcomes = await asyncio.gather(
            manager.record_chat_credentials(identifier, "chat-a", "token-a"),
            other.record_chat_credentials(identifier, "chat-b", "token-b"),
        )
        self.assertEqual(outcomes[0], outcomes[1])
        self.assertIn(outcomes[0], (("chat-a", "token-a"), ("chat-b", "token-b")))
        writes = cache.writes
        record = await manager.get_session(identifier)
        self.assertEqual(cache.writes, writes)
        record["api_key"] = "attacker"
        await manager.record_client_info(identifier, "Editor", "2.0")
        restored = await manager.get_session(identifier)
        self.assertEqual(restored["api_key"], "key-a")
        self.assertEqual(
            (restored["chat_uuid"], restored["restore_token"]), outcomes[0]
        )

    async def test_legacy_store_keeps_its_own_admission_policy(self):
        store = LegacyCacheSessionStore(FakeCache())
        manager = SessionManager(store=store)
        identifier = await manager.create_session("docs", metadata="x" * 9000)
        await manager.record_client_info(identifier, "e" * 200, "1.0")
        await manager.record_chat_credentials(identifier, "chat", "t" * 9000)

        record = await manager.get_session(identifier)

        self.assertEqual(record["metadata"], "x" * 9000)
        self.assertEqual(record["client_name"], "e" * 200)
        self.assertEqual(record["restore_token"], "t" * 9000)


class DefaultSessionStoreCompatibilityTest(IsolatedAsyncioTestCase):
    async def test_default_store_accepts_previous_capacity_and_large_records(self):
        manager = SessionManager()
        identifier = await manager.create_session("docs", metadata="x" * (32 * 1024))
        for _ in range(1100):
            await manager.create_session("docs")

        self.assertIsNone(manager._store.bounded_admission_version)
        self.assertEqual(manager.storage_key(identifier), identifier)
        self.assertEqual(len(manager._store.sessions), 1101)
        self.assertEqual(
            len((await manager.get_session(identifier))["metadata"]), 32 * 1024
        )

    async def test_default_expiry_is_idle_only_without_a_new_absolute_lifetime(self):
        manager = SessionManager()
        identifier = await manager.create_session("docs")
        record = manager._store.sessions[identifier]
        record["created_at"] = datetime.now() - timedelta(days=2)

        self.assertIsNotNone(await manager.get_session(identifier))

        record["last_active"] = datetime.now() - timedelta(seconds=SESSION_TIMEOUT + 1)
        self.assertIsNone(await manager.get_session(identifier))
        self.assertNotIn(identifier, manager._store.sessions)


class SessionSecurityTest(IsolatedAsyncioTestCase):
    async def test_namespaced_managers_cannot_read_or_delete_each_others_ids(self):
        store = InMemorySessionStore(limits=SessionLimits())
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
        store = InMemorySessionStore(limits=SessionLimits())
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

        store = InMemorySessionStore(limits=SessionLimits())
        manager = SessionManager(store=store)
        await manager.create_session("docs")
        store.sessions = IndexedOnly(store.sessions)
        await manager.cleanup_expired_sessions()
        self.assertEqual(len(store.sessions), 1)

    async def test_reads_cannot_mutate_stored_credentials_or_budget_metadata(self):
        store = InMemorySessionStore(limits=SessionLimits())
        manager = SessionManager(store=store)
        identifier = await manager.create_session("docs", api_key="key-a")
        record = await manager.get_session(identifier)
        record.update(api_key="key-b", source_id="another")
        retained = await manager.get_session(identifier)
        self.assertEqual((retained["api_key"], retained["source_id"]), ("key-a", ""))

    async def test_incomplete_legacy_store_fails_before_any_write(self):
        class LegacyStore:
            async def set(self, *args):
                raise AssertionError("Unbounded store was used")

        with self.assertRaisesRegex(ValueError, "shared-storage protocol"):
            SessionManager(store=LegacyStore())

    async def test_store_advertising_bounded_v1_must_implement_that_contract(self):
        class IncompleteBoundedStore(LegacyCacheSessionStore):
            bounded_admission_version = 1
            limits = SessionLimits()

        with self.assertRaisesRegex(ValueError, "bounded admission"):
            SessionManager(store=IncompleteBoundedStore(FakeCache()))

    async def test_authority_cannot_be_changed_by_record_update(self):
        store = InMemorySessionStore(limits=SessionLimits())
        manager = SessionManager(store=store)
        identifier = await manager.create_session("docs", api_key="key-a")
        record = await manager.get_session(identifier)
        record["api_key"] = "key-b"
        with self.assertRaises(SessionCapacityError):
            await store.set_bounded(manager.storage_key(identifier), record)
        self.assertEqual((await manager.get_session(identifier))["api_key"], "key-a")
