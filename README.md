<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./logo-dark.png" />
    <img alt="Biel.ai" src="./logo.png" width="120" />
  </picture>
  <h1>Biel.ai MCP Server</h1>
</div>

Connect Claude Code, Codex, Grok Build, or GitHub Copilot to the documentation you index in [Biel.ai](https://biel.ai/). This Model Context Protocol (MCP) server lets your assistant search the docs, read a page, and cite the source in your editor.

You don’t have to know that the guide you need is called *Rotating API keys*. Ask in your own words.

> Can I replace a key without taking my app offline? Check our docs, show me the steps, and link to the guide.

- [Use the hosted server](#use-the-hosted-server) to connect with a URL. No installation required.
- [Host the server yourself](#self-hosting-optional) with Python or Docker. Biel.ai still hosts the index and handles searches, document reads, and generated answers.

## Use the hosted server

1. Open a [project with indexed content](https://docs.biel.ai/quickstart) in the [Biel.ai dashboard](https://app.biel.ai/).
2. In **Settings** > **MCP**, select **Enable MCP server** and click **Save**.
3. Under **MCP endpoint**, choose your client from **Use these docs in**. Run the copied command for Claude Code or Codex, or confirm setup in Grok Build or VS Code.

If you don’t see your client or the menu, click **Copy URL** and add the complete URL to your client’s MCP settings using **Streamable HTTP**.

If you’re reading someone else’s docs, look for **More options** (⋯) in the assistant widget. You can [connect from the widget](https://docs.biel.ai/integrations/mcp-server#one-click-configuration) without dashboard access.

[Test the connection](#test-the-connection) with a question about your docs.

## Self-hosting (optional)

Run the server on the same machine as your AI client. You can check its health without an account. To query your docs, [enable MCP](#use-the-hosted-server) on a project with indexed content.

Clone the repository and choose **Python** or **Docker**.

```sh
git clone https://github.com/TechDocsStudio/biel-mcp.git
cd biel-mcp
```

### Run with Python

These commands use Python 3.10 or later on macOS or Linux.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
BIEL_MCP_HOST=127.0.0.1 biel-mcp
```

### Run with Docker

```sh
docker build -t biel-mcp .
docker run --rm -p 127.0.0.1:7832:7832 biel-mcp
```

### Connect to your local server

Leave the server running. In another terminal, check that it responds.

```sh
curl -fsS http://127.0.0.1:7832/health
```

Look for `"status":"ok"` and `"service":"biel-ai-mcp"`.

In **Settings** > **MCP**, copy your project’s **MCP endpoint**. Replace the scheme and hostname with `http://127.0.0.1:7832`. Keep the path and query string.

| Server | Example endpoint |
| --- | --- |
| Hosted | `https://mcp.biel.ai/v2/demo123456/mcp?metadata=mcp` |
| Local | `http://127.0.0.1:7832/v2/demo123456/mcp?metadata=mcp` |

Add the local URL to your client as a **Streamable HTTP** server. For example, the following command adds the server to Codex. Replace the example URL with your local project URL.

```sh
codex mcp add product-docs --url "http://127.0.0.1:7832/v2/demo123456/mcp?metadata=mcp"
```

If your client runs on another machine, [deploy an HTTPS endpoint](./docs/deployment.md) it can reach.

## Test the connection

Check that your client lists the three [tools](#available-tools). Then ask about a topic in your docs.

> Use `biel_search` to find the authentication guide. Read it with `biel_get_document` and show me the required headers with a link to the source.

Open the source link and check the headers against the guide. This confirms your client can retrieve content from the right project.

## Troubleshooting

| Problem | What to check |
| --- | --- |
| The client cannot connect | Use the full project endpoint. Check that the client supports Streamable HTTP. For a stdio-only client, see the [bridge example](./example-mcp.json). |
| The tools appear but access is denied | Check the project slug and confirm MCP is enabled. For [private projects](https://docs.biel.ai/integrations/mcp-server#configuration-parameters), use your client's private header settings for `Authorization: Api-Key YOUR_API_KEY`. Keep keys out of shared configuration. |
| Search returns outdated results | Refresh the source in Biel.ai, then search again to get the current document IDs. |

## Available tools

| Tool | When to use it |
| --- | --- |
| `biel_search` | Find relevant passages and source references across indexed pages, files, repositories, and OpenAPI documents. |
| `biel_get_document` | Read a document using the `document_id` returned by search. |
| `biel_ai` | Ask Biel.ai to generate an answer with sources and handle follow-up questions. |

## Contributing

From the repository root with your virtual environment active, install the test dependencies and run the suite.

```sh
python -m pip install '.[test]'
python -m unittest discover -s tests -v
```

[Report an issue](https://github.com/TechDocsStudio/biel-mcp/issues) with your client, transport, and steps to reproduce it. Remove API keys and private content from examples.

[Documentation](https://docs.biel.ai/integrations/mcp-server) · [License](./LICENSE.md) · [Support](mailto:support@biel.ai)
