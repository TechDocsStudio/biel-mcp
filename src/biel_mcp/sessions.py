"""Compatible application state with optional bounded admission and namespaces."""

import base64
import binascii
import copy
import json
import logging
import time
import uuid
from collections import Counter, OrderedDict
from datetime import datetime
from typing import Any, Protocol

from .config import (
    CLIENT_IDENTITY_MAX_LENGTH,
    DEFAULT_BASE_URL,
    MAX_API_KEY_CHARS,
    MAX_DOMAIN_CHARS,
    MAX_METADATA_CHARS,
    MAX_PROJECT_SLUG_CHARS,
    PROJECT_SLUG_PATTERN,
    SESSION_TIMEOUT,
    SessionLimits,
)

logger = logging.getLogger("biel-mcp")
SCHEMA_VERSION = 1
RECORD_KINDS = frozenset({"transport", "conversation"})


class SessionCapacityError(ValueError):
    """The bounded application state store cannot admit this record."""


def restore_token_issued_at(token: str) -> int | None:
    """Read issuance ordering only; Biel's API authenticates each capability."""
    try:
        decoded = base64.urlsafe_b64decode(token)
        if decoded[0] == 0x80 and len(decoded) >= 9:
            return int.from_bytes(decoded[1:9], "big")
    except (TypeError, ValueError, IndexError, binascii.Error):
        pass
    return None


def _record_size(record):
    if len(record) > 24 or any(
        not isinstance(key, str)
        or len(key) > 64
        or not isinstance(value, (str, datetime, int))
        or (isinstance(value, str) and len(value) > 8192)
        for key, value in record.items()
    ):
        raise SessionCapacityError("Session fields exceed storage limits.")
    return len(
        json.dumps(
            record,
            ensure_ascii=False,
            separators=(",", ":"),
            default=lambda value: value.isoformat(timespec="microseconds"),
        ).encode("utf-8")
    )


class SessionStore(Protocol):
    """Original shared-store contract; credential pairs are claimed atomically."""

    async def get(self, session_id: str) -> dict[str, Any] | None: ...
    async def set(self, session_id: str, session: dict[str, Any]) -> None: ...
    async def delete(self, session_id: str) -> bool: ...
    async def touch(self, session_id: str) -> None: ...
    async def claim_chat_credentials(
        self, session_id: str, chat_uuid: str, restore_token: str
    ) -> tuple[str, str]: ...
    async def purge_expired(self) -> None: ...


class BoundedSessionStore(Protocol):
    """Opt-in admission, update and expiry enforcement with typed namespaces."""

    bounded_admission_version: int
    limits: SessionLimits

    async def get(self, session_id: str) -> dict[str, Any] | None: ...
    async def set_bounded(self, session_id: str, session: dict[str, Any]) -> bool: ...
    async def delete(self, session_id: str) -> bool: ...
    async def touch(self, session_id: str) -> None: ...
    async def update_client_info(
        self, session_id: str, name: str, version: str
    ) -> None: ...
    async def claim_chat_credentials(
        self, session_id: str, chat_uuid: str, restore_token: str
    ) -> tuple[str, str]: ...
    async def purge_expired(self) -> None: ...


class InMemorySessionStore:
    """Original idle-expiring storage; explicit limits enable bounded protocol v1."""

    def __init__(self, *, limits: SessionLimits | None = None, clock=time.monotonic):
        if limits is not None and not isinstance(limits, SessionLimits):
            raise ValueError("limits must be a SessionLimits instance")
        self.limits = limits
        self.bounded_admission_version = 1 if limits is not None else None
        self._clock = clock
        self.sessions: dict[str, dict[str, Any]] = {}
        self._idle = OrderedDict()
        self._absolute = OrderedDict()
        self._sizes = {}
        self._project_counts = Counter()
        self._source_counts = Counter()
        self._bytes = 0

    def _remove(self, key):
        record = self.sessions.pop(key, None)
        self._idle.pop(key, None)
        self._absolute.pop(key, None)
        size = self._sizes.pop(key, None)
        if size is not None and record is not None:
            self._bytes -= size
            for counter, value in (
                (self._project_counts, record["project_slug"]),
                (self._source_counts, record["source_id"]),
            ):
                counter[value] -= 1
                if not counter[value]:
                    del counter[value]
        return record is not None

    def _purge(self):
        if self.limits is None:
            for key in list(self.sessions):
                self._get(key)
            return
        now = self._clock()
        for index in (self._idle, self._absolute):
            while index and next(iter(index.values())) <= now:
                self._remove(next(iter(index)))

    def _get(self, key):
        if self.limits is not None:
            self._purge()
        record = self.sessions.get(key)
        if record is None:
            return None
        try:
            expired = (
                (datetime.now() - record["last_active"]).total_seconds()
                > SESSION_TIMEOUT
                if self.limits is None
                else (
                    key not in self._sizes
                    or (datetime.now() - record["last_active"]).total_seconds()
                    > self.limits.idle_timeout
                    or (datetime.now() - record["created_at"]).total_seconds()
                    > self.limits.max_lifetime
                )
            )
        except (KeyError, TypeError):
            expired = True
        if expired:
            self._remove(key)
            return None
        return record

    async def get(self, session_id):
        record = self._get(session_id)
        return record if self.limits is None else copy.deepcopy(record)

    def _set_bounded(self, key, record):
        if self.limits is None:
            raise ValueError("Bounded admission requires explicit SessionLimits.")
        self._purge()
        size = _record_size(record)
        previous = self._get(key)
        if (
            record.get("record_kind") not in RECORD_KINDS
            or type(record.get("schema_version")) is not int
            or record.get("schema_version") != SCHEMA_VERSION
            or not isinstance(record.get("project_slug"), str)
            or not isinstance(record.get("source_id"), str)
            or not key.endswith(":" + str(record.get("id", "")))
            or not key.startswith(
                f"biel-mcp:{record['record_kind']}:v{SCHEMA_VERSION}:"
            )
        ):
            raise SessionCapacityError("Invalid application state record.")
        if previous is not None and any(
            previous.get(field) != record.get(field)
            for field in (
                "id",
                "record_kind",
                "schema_version",
                "project_slug",
                "source_id",
                "api_key",
                "base_url",
                "created_at",
            )
        ):
            raise SessionCapacityError("Session authority is immutable.")
        if (
            size > self.limits.max_record_bytes
            or self._bytes - self._sizes.get(key, 0) + size > self.limits.max_bytes
        ):
            return False
        if previous is None and (
            len(self._sizes) >= self.limits.max_records
            or self._project_counts[record["project_slug"]]
            >= self.limits.max_project_records
            or self._source_counts[record["source_id"]]
            >= self.limits.max_source_records
        ):
            return False
        if previous is None:
            self._project_counts[record["project_slug"]] += 1
            self._source_counts[record["source_id"]] += 1
            self._absolute[key] = self._clock() + self.limits.max_lifetime
        self._bytes += size - self._sizes.get(key, 0)
        self._sizes[key] = size
        self.sessions[key] = copy.deepcopy(record)
        self._idle.pop(key, None)
        self._idle[key] = self._clock() + self.limits.idle_timeout
        return True

    async def set_bounded(self, session_id, session):
        # No await divides admission and mutation; one event loop owns this store.
        return self._set_bounded(session_id, session)

    async def set(self, session_id, session):
        if self.limits is None:
            self.sessions[session_id] = session
        elif not self._set_bounded(session_id, session):
            raise SessionCapacityError("Session storage limit reached.")

    async def delete(self, session_id):
        return self._remove(session_id)

    async def touch(self, session_id):
        record = self._get(session_id)
        if record is not None:
            record["last_active"] = datetime.now()
            if self.limits is not None:
                self._idle.pop(session_id, None)
                self._idle[session_id] = self._clock() + self.limits.idle_timeout

    async def update_client_info(self, session_id, name, version):
        record = self._get(session_id)
        if record is None or (
            record.get("client_name"),
            record.get("client_version"),
        ) == (name, version):
            return
        replacement = {**record, "client_name": name, "client_version": version}
        if self.limits is None:
            self.sessions[session_id] = replacement
        elif not self._set_bounded(session_id, replacement):
            raise SessionCapacityError("Session storage limit reached.")

    async def claim_chat_credentials(self, session_id, chat_uuid, restore_token):
        record = self._get(session_id)
        if record is None:
            return "", ""
        replacement = dict(record)
        if not record["chat_uuid"]:
            replacement.update(chat_uuid=chat_uuid, restore_token=restore_token)
        elif record["chat_uuid"] == chat_uuid:
            previous_time = restore_token_issued_at(record.get("restore_token", ""))
            candidate_time = restore_token_issued_at(restore_token)
            if candidate_time is not None and (
                previous_time is None or candidate_time > previous_time
            ):
                replacement["restore_token"] = restore_token
        if self.limits is None:
            self.sessions[session_id] = replacement
        elif not self._set_bounded(session_id, replacement):
            raise SessionCapacityError("Session storage limit reached.")
        return replacement["chat_uuid"], replacement["restore_token"]

    async def purge_expired(self):
        self._purge()


class SessionManager:
    """Preserve legacy store contracts and accept explicit bounded adapters."""

    def __init__(
        self,
        *,
        store: SessionStore | BoundedSessionStore | None = None,
        kind="conversation",
    ):
        if kind not in RECORD_KINDS:
            raise ValueError("Unknown application state kind")
        self.kind = kind
        self._store = store if store is not None else InMemorySessionStore()
        version = getattr(self._store, "bounded_admission_version", None)
        self._bounded = version is not None
        methods = ("get", "delete", "touch", "claim_chat_credentials", "purge_expired")
        if self._bounded:
            if (
                type(version) is not int
                or version != 1
                or not isinstance(getattr(self._store, "limits", None), SessionLimits)
            ):
                raise ValueError(
                    "Session stores require bounded admission protocol v1."
                )
            methods += ("set_bounded", "update_client_info")
            message = "Session stores require bounded admission protocol v1."
        else:
            methods += ("set",)
            message = "Session stores require the original shared-storage protocol."
        if any(not callable(getattr(self._store, name, None)) for name in methods):
            raise ValueError(message)

    def storage_key(self, session_id):
        if not self._bounded:
            return session_id
        return f"biel-mcp:{self.kind}:v{SCHEMA_VERSION}:{session_id}"

    @staticmethod
    def _valid_id(identifier):
        if not isinstance(identifier, str) or len(identifier) != 36:
            return False
        try:
            value = uuid.UUID(identifier)
            return value.version == 4 and str(value) == identifier
        except ValueError:
            return False

    async def create_session(
        self,
        project_slug,
        api_key="",
        base_url=DEFAULT_BASE_URL,
        domain="",
        metadata="",
        client_name="",
        client_version="",
        source_id="",
    ):
        values = {
            "project_slug": project_slug,
            "api_key": api_key,
            "base_url": base_url,
            "domain": domain,
            "metadata": metadata,
            "client_name": client_name,
            "client_version": client_version,
            "source_id": source_id,
        }
        if (
            any(not isinstance(value, str) for value in values.values())
            or not project_slug
        ):
            raise SessionCapacityError("Session fields exceed storage limits.")
        if self._bounded and (
            any(len(value) > 8192 for value in values.values())
            or len(project_slug) > MAX_PROJECT_SLUG_CHARS
            or not PROJECT_SLUG_PATTERN.fullmatch(project_slug)
            or len(api_key) > MAX_API_KEY_CHARS
            or len(base_url) > MAX_DOMAIN_CHARS
            or len(domain) > MAX_DOMAIN_CHARS
            or len(metadata) > MAX_METADATA_CHARS
            or len(source_id) > 128
        ):
            raise SessionCapacityError("Session fields exceed storage limits.")
        if self._bounded and (
            len(client_name) > CLIENT_IDENTITY_MAX_LENGTH
            or len(client_version) > CLIENT_IDENTITY_MAX_LENGTH
        ):
            raise SessionCapacityError("Client identity exceeds storage limits.")
        identifier = str(uuid.uuid4())
        now = datetime.now()
        record = {
            **values,
            "id": identifier,
            "chat_uuid": "",
            "restore_token": "",
            "created_at": now,
            "last_active": now,
        }
        if self._bounded:
            record.update(record_kind=self.kind, schema_version=SCHEMA_VERSION)
            if not await self._store.set_bounded(self.storage_key(identifier), record):
                raise SessionCapacityError("Session storage limit reached.")
        else:
            record.pop("source_id")
            await self._store.set(identifier, record)
        logger.info(
            "MCP application state created", extra={"event": "mcp.session_created"}
        )
        return identifier

    async def _record(self, session_id):
        if not self._valid_id(session_id):
            return None
        record = await self._store.get(self.storage_key(session_id))
        if not isinstance(record, dict) or record.get("id", session_id) != session_id:
            return None
        if (
            self._bounded or "record_kind" in record or "schema_version" in record
        ) and (
            record.get("id") != session_id
            or record.get("record_kind") != self.kind
            or type(record.get("schema_version")) is not int
            or record.get("schema_version") != SCHEMA_VERSION
        ):
            return None
        return record

    async def record_client_info(self, session_id, client_name, client_version):
        if not client_name:
            return
        if not all(
            isinstance(value, str)
            and (not self._bounded or len(value) <= CLIENT_IDENTITY_MAX_LENGTH)
            for value in (client_name, client_version)
        ):
            raise SessionCapacityError("Client identity exceeds storage limits.")
        record = await self._record(session_id)
        if record is None:
            return
        if self._bounded:
            await self._store.update_client_info(
                self.storage_key(session_id), client_name, client_version
            )
        elif (record.get("client_name"), record.get("client_version")) != (
            client_name,
            client_version,
        ):
            replacement = {
                **record,
                "client_name": client_name,
                "client_version": client_version,
            }
            await self._store.set(session_id, replacement)

    async def record_chat_credentials(self, session_id, chat_uuid, restore_token):
        if not all(
            isinstance(value, str) and (not self._bounded or len(value) <= 8192)
            for value in (chat_uuid, restore_token)
        ):
            raise SessionCapacityError("Chat credentials exceed storage limits.")
        if await self._record(session_id) is None:
            return "", ""
        return await self._store.claim_chat_credentials(
            self.storage_key(session_id), chat_uuid, restore_token
        )

    async def get_session(self, session_id):
        record = await self._record(session_id)
        if record is not None:
            await self._store.touch(self.storage_key(session_id))
        return record

    async def delete_session(self, session_id):
        if await self._record(session_id) is None:
            return False
        return await self._store.delete(self.storage_key(session_id))

    async def cleanup_expired_sessions(self):
        await self._store.purge_expired()
