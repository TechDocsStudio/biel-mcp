"""Public search fields shared by MCP discovery, request validation and excerpts."""

import json
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter, with_config
from typing_extensions import TypedDict

Text = Annotated[str, Field(min_length=1, max_length=512)]
PositiveNumber = Annotated[int, Field(ge=1, le=2147483647)]


class SearchMetadata(TypedDict, total=False):
    filename: Text
    file_extension: Text
    github_ref: Text
    github_ref_type: Literal["default", "branch", "tag"]
    github_thread_kind: Literal["issue", "pull_request"]
    github_thread_number: PositiveNumber
    github_state: Literal["open", "closed"]
    github_merged: bool
    github_draft: bool
    api_method: Text
    api_path: Text
    api_operation_id: Text
    api_version: Text
    api_deprecated: bool
    language: Text
    docs_version: Text
    video_chapter: Text


@with_config(
    extra="forbid",
    strict=True,
    json_schema_extra={"minProperties": 1, "maxProperties": 10},
)
class SearchFilters(SearchMetadata, total=False):
    file_path: Text
    page: PositiveNumber
    sheet: Text
    video_time_seconds: Annotated[int, Field(ge=0, le=2147483647)]


_FILTERS = TypeAdapter(SearchFilters)
_EXACT = {
    "github_thread_number",
    "file_path",
    "filename",
    "api_operation_id",
    "api_path",
}


def validate_search_options(arguments: dict) -> str | None:
    if type(arguments.get("include_metadata", False)) is not bool:
        return "include_metadata must be a boolean."
    filters = arguments.get("filters")
    if filters is None and not arguments.get("include_metadata"):
        return None
    if filters is not None:
        if not isinstance(filters, dict) or not 1 <= len(filters) <= 10:
            return "Specify between one and ten search filters."
        try:
            _FILTERS.validate_python(filters)
        except ValueError:
            return "Invalid search filters."
    query = arguments["message"].strip()
    if query == "*":
        if not _EXACT.intersection(filters or {}):
            return "Exact search requires a thread number, filename, file path, API operation ID or API path."
    elif not 3 <= len(query) <= 500:
        return "Use 3 to 500 characters for search with filters or metadata."
    return None


def metadata_line(result: dict) -> str:
    """Format only public scalar fields, including false flags and zero timestamps."""
    metadata = result.get("metadata")
    fields = {}
    if isinstance(metadata, dict):
        fields.update(
            (key, value)
            for key, value in metadata.items()
            if key in SearchMetadata.__annotations__ and type(value) in (str, bool, int)
        )
    for key in ("file_path", "page", "sheet", "start_ms", "end_ms"):
        value = result.get(key)
        if type(value) in (str, int) and value != "":
            fields[key] = value
    return "\nMetadata: " + json.dumps(fields, ensure_ascii=False) if fields else ""
