<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./logo-dark.png" />
    <img alt="Biel.ai" src="./logo.png" width="120" />
  </picture>
  <h1>Biel.ai MCP Server</h1>
  <h3>Give AI assistants context from technical documentation</h3>
</div>

[Biel.ai](https://biel.ai) turns technical documentation into answers for users and context for AI agents, with links back to the sources. This MCP server connects Claude Code, Codex, Cursor, and other compatible clients to documentation indexed in a Biel.ai project.

The usual workflow is to search for relevant content, retrieve indexed documents when more context is needed, and answer in the calling AI assistant. Biel.ai can also generate an answer when you explicitly request one. Check the retrieved content and references when using a generated answer.

![Demo](./demo.png)

> Requires a Biel.ai account, indexed sources, and hosted MCP enabled on a plan that includes it. [Create an account](https://app.biel.ai/accounts/signup/) and follow the [MCP setup guide](https://docs.biel.ai/integrations/mcp-server).

## Getting started

### 1. Enable MCP and copy your endpoint

Open your project in Biel.ai, go to **Settings** > **MCP**, enable the MCP server, and save. Copy the complete endpoint supplied for your project.

### 2. Connect your AI client

Use the canonical documentation for client-specific steps:

- For Claude Code and Codex, use the [manual setup guide](https://docs.biel.ai/integrations/mcp-server#manual-configuration) and your client's HTTP configuration format.
- [Connect ChatGPT](https://docs.biel.ai/integrations/chatgpt-plugin) or [Claude](https://docs.biel.ai/integrations/claude-connector).
- For Cursor and VS Code / Copilot, use the widget's **Connect** menu or the [manual setup guide](https://docs.biel.ai/integrations/mcp-server#manual-configuration).

The [example configuration](./example-mcp.json) uses `mcp-remote` as a bridge for clients without native Streamable HTTP support. Clients with native HTTP support should connect directly using their own configuration format.

### 3. Verify retrieval

Confirm the client discovers `biel_search`, `biel_get_document`, and `biel_ai`. Ask a question your indexed documentation covers:

```text
Use biel_search to find our API authentication instructions. Read relevant
results with biel_get_document and explain the required headers with source links.
```

Check the retrieved text and citations against the documentation. MCP serves indexed content. Refresh sources in Biel.ai after documentation changes and search again for current document IDs.

## Choose generated answers or search

The server exposes three tools:

- `biel_ai`: ask Biel.ai to generate an answer, with conversational context. Existing calls using `message` continue to generate answers.
- `biel_search`: hybrid keyword and semantic search over indexed web pages, uploaded files, repositories and OpenAPI sources, without answer generation.
- `biel_get_document`: read the complete indexed text of a document returned by search.

Call `biel_search` with a natural-language question or search terms:

```json
{"query": "How do I authenticate with the SDK?", "limit": 5}
```

Search requests the API's `search_type=hybrid&source_types=all`. The REST API defaults to `search_type=keyword`, independently of the selected sources. Results include chunk text, source type, a `document_id`, and any page or sheet reference. Documents without a URL are cited by title and location. The `limit` argument controls how many chunks are returned (default 5, maximum 20).

Use `biel_get_document` with a search result's `document_id` to read the complete indexed document without visiting its source site:

```json
{"document_id": "DOCUMENT_ID_FROM_SEARCH", "limit": 20}
```

## Continue a generated conversation

Streamable HTTP clients using MCP protocol `2025-11-25` or earlier continue the same `biel_ai` chat within a connection. The client sends the `Mcp-Session-Id` returned during initialization automatically. Reconnecting starts a new conversation.

Clients using protocol `2026-07-28` do not initialize a session. Call `biel_ai` without `conversation_id` to start a conversation:

```json
{"message": "How do I authenticate with the SDK?"}
```

The result includes an opaque conversation ID in its text and in `structuredContent.conversation_id`. Pass that value on the next call:

```json
{"message": "Can I rotate that credential?", "conversation_id": "CONVERSATION_ID_FROM_PREVIOUS_RESULT"}
```

Use the same project endpoint, API key and Biel backend. Omitting `conversation_id` starts a new conversation. An expired or invalid identifier returns a tool error. Search and document reads do not create or change a conversation.

Conversation state expires after 15 minutes of inactivity with the default timeout. Self-hosted servers retain it for the configured read timeout plus five minutes. Treat a conversation ID as a private identifier. Never supply an API chat UUID or a restore token.

## Troubleshooting

Public projects do not need an API key. For a server running this package revision, private projects use `Authorization: Api-Key YOUR_API_KEY` on every HTTP request. The key needs `search` permission for retrieval and `chats_create` for generated answers. Configure the header in the client's private HTTP settings, not in the endpoint URL.

Existing hosted installations may run an older package revision. Follow the endpoint supplied by that installation until its operator coordinates the header-authentication upgrade. This local package change does not upgrade a hosted service.

A `domain` query parameter is needed when allowed domains are configured. See [connection parameters](https://docs.biel.ai/integrations/mcp-server#configuration-parameters) before connecting a private or domain-restricted project. Keep keys out of shared configuration and logs. New self-hosted installations reject `api_key` query parameters by default.

## Self-hosting (optional)

Use Python 3.10 or later. The server uses `MCPServer` from the official Python MCP SDK 2.3.

Streamable HTTP is available at `/mcp/PROJECT_SLUG` and `/v2/PROJECT_SLUG/mcp`. Existing hosted endpoint configurations continue to work. Legacy SSE is disabled by default. Operators can enable `/sse?project_slug=PROJECT_SLUG` with `BIEL_MCP_ENABLE_SSE=true` or `create_app(enable_sse=True)`. Its client follows the `/messages/` endpoint announced by the server and must send the same authorization header on both requests. Streams expire after 120 seconds with default limits, so clients must reconnect.

Run standalone SSE with one process. Its live connection belongs to that process. For an HTTP deployment with multiple workers, provide shared session and conversation storage through the application factory. The Django integration uses its shared cache. The standalone default stores this state in memory, so restarting it loses conversations.

### Local development

```bash
# Clone and run locally
git clone https://github.com/TechDocsStudio/biel-mcp
cd biel-mcp
pip install .
biel-mcp
```

Install the test dependencies and run the package tests:

```bash
pip install '.[test]'
python -m unittest discover -s tests -v
```

### Use as a Python package

Applications that host their own ASGI stack can install a released revision and import its ASGI application:

```bash
pip install "biel-mcp @ git+https://github.com/TechDocsStudio/biel-mcp.git@VERSION"
```

```python
from biel_mcp.server import app
```

Use `create_app()` from the same module for an independent application instance. Pass `api_base_url` for the backend origin. Streamable HTTP is the default transport.

The default Host allowlist accepts only `localhost`, `127.0.0.1` and `[::1]`, including their ports. Requests carrying an Origin header are rejected unless it appears in the explicit `allowed_origins` list. When mounting the app, configure the external Host names and browser Origins that the host application actually serves:

```python
from biel_mcp.server import create_app

app = create_app(
    allowed_hosts=["mcp.example.com"],
    allowed_origins=["https://docs.example.com"],
)
```

Host entries are authorities without a scheme and may end in `:*` to allow ports. Origins are exact HTTP(S) origins without a path. Wildcard Hosts or Origins cannot disable the boundary. CORS exposes only explicitly allowed Origins.

For shared state, pass `store` and `conversation_store` implementing the bounded `SessionStore` contract in `biel_mcp.sessions`. An adapter must declare `bounded_admission_version = 1`, provide `SessionLimits`, and atomically enforce record-count, byte, tenant/source and lifetime ceilings during creation and updates. Older unbounded adapters are rejected at startup. With default in-memory storage, both record kinds share ceilings of 1,024 records total, 128 per project, 64 per source, 16 KiB per record and 8 MiB total. Idle expiry defaults to 15 minutes and absolute lifetime to one hour. `SessionLimits` allows positive finite overrides. Transport and conversation IDs use separate typed namespaces. Native HTTP clients must repeat the same project, backend and API key when resuming or deleting a session.

Before upgrading an embedded host, adapt and test its shared-store implementation against this contract. The existing Django cache adapter needs atomic bounded admission and support for typed storage keys before its package dependency can be updated. Coordinate that migration with the mounted application's Host and Origin allowlists.

Uvicorn starts the application's ASGI lifespan automatically. When mounting it inside another ASGI application, the host must enter `app.router.lifespan_context(app)` during startup and exit it during shutdown. Mounting an HTTP subapplication does not start its resources automatically.

Set `BIEL_BASE_URL` to select your Biel backend when running the CLI. `BIEL_ALLOWED_BASE_URLS` is a comma-separated list of backend origins the operator allows. A client-supplied `base_url` must match that list. `BIEL_MCP_READ_TIMEOUT_SECONDS` sets the upstream read timeout, with a default of 600 seconds.

The CLI listens on `127.0.0.1` by default and does not trust Uvicorn proxy headers. Set `BIEL_MCP_HOST` to change the listener, `BIEL_MCP_ALLOWED_HOSTS` to a comma-separated Host allowlist, and `BIEL_MCP_ALLOWED_ORIGINS` to a comma-separated browser Origin allowlist. HTTP attribution uses the actual peer by default. Applications may explicitly configure trusted proxy CIDRs when calling the IP resolver.

`BIEL_MCP_ALLOW_LEGACY_QUERY_API_KEY=true` enables temporary compatibility with old URL-key clients. Prefer migrating clients to headers. This option does not permit a different key to reuse a session, and conflicting header/query credentials are rejected.

### HTTP resource limits

The ASGI boundary rejects oversized bodies before SDK parsing, including chunked uploads. JSON batches are rejected. Default limits apply per server process:

| Resource | Default |
| --- | --- |
| Request body | 1 MiB |
| JSON structure | 10,000 nodes, depth 32 |
| Body upload deadline | 10 seconds |
| Active HTTP requests and tool executions | 32 total, 4 per peer |
| Request admission | 600 per minute total, 60 per peer |
| Rate-limit identities retained | 1,024 |
| Open transport streams | 4 total, 1 per peer |
| Stream lifetime | 120 seconds |
| Tool/request deadline | Upstream read timeout plus 30 seconds |

Admission rejects excess work instead of creating an unbounded queue. Timed-out work releases its slots. Native SSE message posts also use the tool-execution budget, independently of their short HTTP acknowledgement. Operators can pass an `HTTPResourceLimits` instance as `create_app(http_limits=...)` to adjust positive finite ceilings. A multi-process host must account for the per-process limits when setting its aggregate service capacity.

Upstream Biel.ai requests have a separate per-process budget, including stdio clients: 16 active requests total and 4 per source, with 2 MiB limits on transferred bytes, decompressed responses and formatted results. Their total deadline is the configured upstream read timeout plus 30 seconds, or 630 seconds by default.

### Docker deployment

```bash
# Docker Compose (recommended)
docker compose up -d --build

# Or Docker directly
docker build -t biel-mcp .
docker run -d -e BIEL_MCP_HOST=0.0.0.0 -p 127.0.0.1:7832:7832 biel-mcp
```

Compose publishes the container only on the host's loopback interface. Exposing it through another interface requires an explicit listener and Host/Origin configuration.

## Support

- **Issues**: [GitHub Issues](https://github.com/techdocsStudio/biel-mcp/issues)
- **Contact**: [support@biel.ai](mailto:support@biel.ai)
- **Custom Demo**: [Book a demo](https://biel.ai/contact)
