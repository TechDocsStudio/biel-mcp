<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./logo-dark.png" />
    <img alt="Biel.ai" src="./logo.png" width="120" />
  </picture>
  <h1>Biel.ai MCP Server</h1>
  <h3>Give AI assistants context from technical documentation</h3>
</div>

[Biel.ai](https://biel.ai) turns technical documentation into answers for users and context for AI agents, with links back to the sources. This MCP server connects Claude Code, Codex, Grok Build (formerly Cursor), and other compatible clients to documentation indexed in a Biel.ai project.

The usual workflow is to search for relevant content, retrieve indexed documents when more context is needed, and answer in the calling AI assistant. Biel.ai can also generate an answer when you explicitly request one. Check the retrieved content and references when using a generated answer.

![The former Cursor interface showing a Docusaurus installation guide retrieved through Biel.ai MCP](./demo.png)

> Requires a Biel.ai account, indexed sources, and hosted MCP enabled on a plan that includes it. [Create an account](https://app.biel.ai/accounts/signup/) and follow the [MCP setup guide](https://docs.biel.ai/integrations/mcp-server).

## Getting started

### 1. Enable MCP and copy your endpoint

Open your project in Biel.ai, go to **Settings** > **MCP**, enable the MCP server, and save. Copy the complete endpoint supplied for your project.

### 2. Connect your AI client

In the Biel.ai widget, click **More options** (`⋯`). Choose your client under **Use these docs in**.

- **Grok Build** and **Copilot (VS code)** start MCP setup in the editor. Older widget versions show **Cursor** for Grok Build.
- **Claude Code** and **Codex** copy a setup command. Run it in your terminal.

If you don't see the widget or the editor doesn't open, [configure the connection manually](https://docs.biel.ai/integrations/mcp-server#manual-configuration) using your project endpoint.

For ChatGPT or Claude, see the [ChatGPT plugin guide](https://docs.biel.ai/integrations/chatgpt-plugin) or the [Claude connector guide](https://docs.biel.ai/integrations/claude-connector).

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

By default, search requests the API's `search_type=hybrid&source_types=all`. The REST API defaults to `search_type=keyword`, independently of the selected sources. Results include chunk text, source type, a `document_id`, and any page or sheet reference. Documents without a URL are cited by title and location. The `limit` argument controls how many chunks are returned (default 5, maximum 20).

To narrow a search, add `filters`. For example, search for authentication in an API version or use `"*"` to look up a file on a specific tag.

```json
{"query": "authentication", "filters": {"api_version": "v2"}}
```

```json
{"query": "*", "filters": {"file_path": "docs/setup.md", "github_ref_type": "tag", "github_ref": "v2"}}
```

Filtered results include available source metadata. Set `"include_metadata": true` to see these details on an ordinary search. If filters are unavailable, refresh your sources and retry. Biel never retries a filtered search without its filters.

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

The result includes an opaque conversation ID in its text and in `structuredContent.conversation_id`. `structuredContent.answer` repeats the answer for clients that read structured content instead of text. Pass that value on the next call:

```json
{"message": "Can I rotate that credential?", "conversation_id": "CONVERSATION_ID_FROM_PREVIOUS_RESULT"}
```

Use the same project endpoint, API key and Biel backend. Omitting `conversation_id` starts a new conversation. An expired or invalid identifier returns a tool error. Search and document reads do not create or change a conversation.

Conversation state expires after 15 minutes of inactivity with the default timeout. Self-hosted servers retain it for the configured read timeout plus five minutes. Treat a conversation ID as a private identifier. Never supply an API chat UUID or a restore token.

## Troubleshooting

Public projects do not need an API key. Private projects need a key with `search` permission for retrieval and `chats_create` for generated answers. Native HTTP clients can send `Authorization: Api-Key YOUR_API_KEY` in their private header settings. Existing `api_key` query parameters remain accepted by default. Keep keys out of shared configuration and logs.

Use the endpoint supplied by the hosted installation. A `domain` query parameter is needed when allowed domains are configured. See [connection parameters](https://docs.biel.ai/integrations/mcp-server#configuration-parameters). This package change does not upgrade a hosted service.

## Self-hosting (optional)

Use Python 3.10 or later. The server uses `MCPServer` from the official Python MCP SDK 2.3.

Streamable HTTP is available at `/mcp/PROJECT_SLUG` and `/v2/PROJECT_SLUG/mcp`. Legacy SSE at `/sse?project_slug=PROJECT_SLUG` remains enabled by default. Set `BIEL_MCP_ENABLE_SSE=false` or `create_app(enable_sse=False)` to disable it. The SSE client follows the `/messages/` endpoint announced by the server.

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

By default, the application preserves the existing hosted Host, Origin and CORS behavior. Operators can enable explicit Host and Origin checks when their deployment is configured for them:

```python
from biel_mcp.server import create_app

app = create_app(
    allowed_hosts=["mcp.example.com"],
    allowed_origins=["https://docs.example.com"],
)
```

Host entries are authorities without a scheme and may end in `:*` to allow ports. Origins are exact HTTP(S) origins without a path. Explicit allowlists reject wildcard entries. Omitting these options leaves policy with the hosting application.

For shared state, existing `SessionStore` adapters continue to work with their original methods and UUID keys. Existing records remain readable. The default in-memory store retains its previous idle-expiry behavior. HTTP session lookup checks the project and backend. Existing private sessions can continue with `Mcp-Session-Id` alone. An explicitly supplied different HTTP key is rejected. Tool-level `api_key` arguments retain their existing behavior.

Bounded storage is optional. Passing `InMemorySessionStore(limits=SessionLimits(...))` enables quotas and typed storage namespaces. Shared adapters can opt in by declaring `bounded_admission_version = 1`, providing `SessionLimits`, and implementing atomic bounded admission and updates. Upgrading Django's cache adapter to that contract remains pending. This change does not change Biel's package pin.

Uvicorn starts the application's ASGI lifespan automatically. When mounting it inside another ASGI application, the host must enter `app.router.lifespan_context(app)` during startup and exit it during shutdown. Mounting an HTTP subapplication does not start its resources automatically.

Set `BIEL_BASE_URL` to select your Biel backend when running the CLI. `BIEL_ALLOWED_BASE_URLS` is a comma-separated list of backend origins the operator allows. A client-supplied `base_url` must match that list. `BIEL_MCP_READ_TIMEOUT_SECONDS` sets the upstream read timeout, with a default of 600 seconds.

A Streamable HTTP tool call that takes more than five seconds is answered as an event stream, if the client accepts `text/event-stream`. The server then sends a heartbeat every five seconds until the result is ready. Heartbeats are progress notifications when the request includes a progress token. Faster calls return JSON. Proxies in front of the server must not buffer event streams.

The CLI retains its `0.0.0.0` listener and Uvicorn proxy-header defaults. Set `BIEL_MCP_HOST` to change the listener and `BIEL_MCP_PROXY_HEADERS=false` to disable proxy-header handling. `BIEL_MCP_ALLOWED_HOSTS` and `BIEL_MCP_ALLOWED_ORIGINS` configure explicit allowlists. HTTP attribution uses the ASGI peer unless trusted proxy CIDRs are explicitly supplied to the IP resolver. Configure the ASGI server's proxy trust for your deployment.

Query API keys remain enabled for compatibility. Operators can migrate clients to headers, then set `BIEL_MCP_ALLOW_LEGACY_QUERY_API_KEY=false`. To require the captured API key on each session request, opt in with `BIEL_MCP_REQUIRE_SESSION_API_KEY=true` or `create_app(require_session_api_key=True)`. Conflicting header/query credentials are always rejected.

### HTTP resource limits

Additional HTTP limits apply only when an operator passes `HTTPResourceLimits` as `create_app(http_limits=...)`. The existing SDK body allowance and transport behavior remain the defaults.

An explicit limits instance adds body and JSON budgets, upload deadlines, request admission and concurrency limits, bounded streams and tool deadlines. Excess work is rejected rather than queued. Limits apply per process. Multi-process hosts must account for aggregate capacity.

Upstream limits are also optional. Pass `UpstreamBudget(UpstreamLimits(...))` as `create_server(upstream_budget=...)` or to an API helper's `budget` argument to enable response byte, JSON, formatted-output, concurrency and total-deadline limits. New field-length caps apply only with that explicit budget. Without it, existing client timeouts and input/output sizes remain supported.

### Pending hardening

Enforcing the new storage contract, restricting tool-level credential overrides, requiring header authentication on every request, restricting Host/Origin and listeners, disabling SSE, and enabling new resource ceilings by default require coordinated deployment or client changes. These defaults remain pending. The corresponding Daybreak findings must not be treated as fully resolved by optional controls alone.

### Docker deployment

```bash
# Docker Compose (recommended)
docker compose up -d --build

# Or Docker directly
docker build -t biel-mcp .
docker run -d -p 7832:7832 biel-mcp
```

Compose retains its existing port publication. Configure the listener, proxy and allowlists for the deployment before enabling restrictive options.

## Support

- **Issues**: [GitHub Issues](https://github.com/techdocsStudio/biel-mcp/issues)
- **Contact**: [support@biel.ai](mailto:support@biel.ai)
- **Custom Demo**: [Book a demo](https://biel.ai/contact)
