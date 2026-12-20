"""Shared package configuration without transport initialization."""

import math
import os
import re
from dataclasses import dataclass

import httpx

SERVER_VERSION = "2.1.1"
SERVER_NAME = "biel-ai-mcp"
DEFAULT_PORT = 7832
DEFAULT_BASE_URL = "https://app.biel.ai"
BIEL_API_PATH_TEMPLATE = "/api/v2/projects/{project_slug}/chats/"
BIEL_SEARCH_PATH_TEMPLATE = "/api/v2/projects/{project_slug}/search/"
BIEL_DOCUMENT_PATH_TEMPLATE = "/api/v2/projects/{project_slug}/documents/{document_id}/"
API_READ_TIMEOUT_SECONDS = float(os.environ.get("BIEL_MCP_READ_TIMEOUT_SECONDS", "600"))
if not math.isfinite(API_READ_TIMEOUT_SECONDS) or API_READ_TIMEOUT_SECONDS <= 0:
    raise ValueError("BIEL_MCP_READ_TIMEOUT_SECONDS must be a positive finite number")
REQUEST_TIMEOUT = httpx.Timeout(
    API_READ_TIMEOUT_SECONDS, connect=5.0, write=10.0, pool=5.0
)
# Keep restore credentials alive beyond the longest upstream read.
SESSION_TIMEOUT = math.ceil(API_READ_TIMEOUT_SECONDS) + 300
# Well below the 60 seconds that clients wait for a response to start.
HEARTBEAT_INTERVAL = 5
PROJECT_SLUG_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
CLIENT_IDENTITY_MAX_LENGTH = 128

# Optional process budgets; bounded shared stores enforce these atomically.


@dataclass(frozen=True)
class SessionLimits:
    max_records: int = 1024
    max_project_records: int = 128
    max_source_records: int = 64
    max_record_bytes: int = 16 * 1024
    max_bytes: int = 8 * 1024 * 1024
    idle_timeout: float = SESSION_TIMEOUT
    max_lifetime: float = max(3600, SESSION_TIMEOUT * 4)

    def __post_init__(self):
        for name in (
            "max_records",
            "max_project_records",
            "max_source_records",
            "max_record_bytes",
            "max_bytes",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("idle_timeout", "max_lifetime"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be positive and finite")


MAX_MESSAGE_CHARS = 10000
MAX_QUERY_CHARS = 4000
MAX_METADATA_CHARS = 8192
MAX_DOMAIN_CHARS = 2048
MAX_API_KEY_CHARS = 4096
MAX_PROJECT_SLUG_CHARS = 128


@dataclass(frozen=True)
class UpstreamLimits:
    max_concurrent: int = 16
    max_source_concurrent: int = 4
    max_wire_bytes: int = 2 * 1024 * 1024
    max_decoded_bytes: int = 2 * 1024 * 1024
    max_result_bytes: int = 2 * 1024 * 1024
    max_json_nodes: int = 100000
    max_json_depth: int = 64
    total_timeout: float = API_READ_TIMEOUT_SECONDS + 30

    def __post_init__(self):
        for name, value in vars(self).items():
            if (
                (name != "total_timeout" and not isinstance(value, int))
                or isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be positive and finite")
