# Deploy the MCP server behind HTTPS

Use this setup when your AI client runs on a different machine from the MCP server. If both run on the same machine, follow the [local setup](../README.md#self-hosting-optional).

The server sends requests to the Biel.ai API at `https://app.biel.ai` by default. Your Biel.ai project controls access to the indexed content. The server accepts a project slug in each request. To serve only one project, restrict the paths your proxy forwards.

## Start the server

[Install the Python package](../README.md#run-with-python) on the machine running your reverse proxy. For example, to serve `https://mcp.example.com` to a web client at `https://docs.example.com`, replace those hosts in the following command.

```sh
BIEL_MCP_HOST=127.0.0.1 \
BIEL_MCP_ALLOWED_HOSTS=mcp.example.com \
BIEL_MCP_ALLOWED_ORIGINS=https://docs.example.com \
BIEL_MCP_ENABLE_SSE=false \
BIEL_MCP_ALLOW_LEGACY_QUERY_API_KEY=false \
BIEL_MCP_REQUIRE_SESSION_API_KEY=true \
biel-mcp
```

This example uses Streamable HTTP. It disables the legacy SSE endpoint and API keys in query strings. Clients that authenticate with a key must send it on each session request.

## Configure the reverse proxy

1. Serve your hostname over HTTPS. Forward the project path, such as `/v2/demo123456/mcp`, to the same path on `http://127.0.0.1:7832`. Preserve the query string.
2. Forward the original `Host`, `Origin`, `Authorization`, and MCP headers. Return the server’s MCP headers to the client. Keep credentials and session IDs out of logs.
3. Allow streaming responses without buffering so clients receive progress during long requests. Set the proxy timeout to cover your longest expected request.

The standalone server keeps conversations in memory. Restarting it clears them. Run one process unless your deployment provides shared session and conversation storage.

## Verify the endpoint

Add `https://mcp.example.com/v2/demo123456/mcp?metadata=mcp` to your client with your own hostname and project slug. For private projects, configure `Authorization: Api-Key YOUR_API_KEY` in the client's private header settings. Grant `search` for retrieval and `chats_create` for generated answers.

[Test a search](../README.md#test-the-connection) from the machine that runs the client. Seeing the tools confirms the client reached the MCP server. Reading a known page also checks access to the project.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| The server returns `421` | Match `BIEL_MCP_ALLOWED_HOSTS` to the host header forwarded by your proxy. Include the port if the header includes it. |
| A browser receives an origin error | Set `BIEL_MCP_ALLOWED_ORIGINS` to the web client's origin, including the scheme and any nonstandard port. Omit the path. Separate multiple origins with commas. |
| Searches work but long answers time out | Check proxy buffering and timeouts. The server waits up to 600 seconds by default for a read from Biel.ai. Set `BIEL_MCP_READ_TIMEOUT_SECONDS` to change this. |
| A private connection stops working after setup | Confirm the client sends the same API key on each request. Reconnect after a server restart. |
