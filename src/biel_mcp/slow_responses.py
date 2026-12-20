"""Keep clients connected while a tool call takes longer than they would wait."""

import asyncio
import json

STREAM_HEADERS = [
    (b"content-type", b"text/event-stream"),
    (b"cache-control", b"no-cache, no-transform"),
    (b"x-accel-buffering", b"no"),
]


def accepts_event_stream(scope):
    accept = b",".join(
        value for name, value in scope["headers"] if name.lower() == b"accept"
    )
    return scope["method"] == "POST" and b"text/event-stream" in accept.lower()


class SlowResponse:
    """Send a response unchanged, or as an event stream once it is slow.

    Clients such as Claude Code give up when a server has not started to respond
    within a minute. A request still running after one interval gets its response
    started, then a heartbeat on every interval until the result is ready.

    Only tool calls qualify: they set ``scope["biel_mcp_progress_token"]``. Other
    methods may still need to choose their status and headers. A token turns
    heartbeats into MCP progress notifications, and ``None`` into comments.
    """

    def __init__(self, *, scope, send, interval):
        self.scope = scope
        self._send = send
        self.interval = interval
        self.answered = False
        self.streaming = False
        self.body = bytearray()
        self.lock = asyncio.Lock()

    async def run(self, app, receive):
        heartbeat = asyncio.create_task(self.keep_alive())
        try:
            await app(self.scope, receive, self.send)
        finally:
            heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)

    async def send(self, message):
        if not self.streaming:
            self.answered = True
            await self._send(message)
            return
        if message["type"] != "http.response.body":
            return
        self.body.extend(message.get("body", b""))
        if message.get("more_body", False):
            return
        async with self.lock:
            self.answered = True
            event = b"event: message\r\ndata: %b\r\n\r\n" % self.body
            await self.write(event if self.body else b"", more_body=False)

    async def keep_alive(self):
        beats = 0
        while True:
            await asyncio.sleep(self.interval)
            if "biel_mcp_progress_token" not in self.scope:
                continue
            async with self.lock:
                if self.answered:
                    return
                if not self.streaming:
                    self.streaming = True
                    await self._send(
                        {
                            "type": "http.response.start",
                            "status": 200,
                            "headers": STREAM_HEADERS,
                        }
                    )
                beats += 1
                await self.write(self.heartbeat(beats), more_body=True)

    def heartbeat(self, beats):
        token = self.scope["biel_mcp_progress_token"]
        if token is None:
            return b": waiting\r\n\r\n"
        notification = {
            "jsonrpc": "2.0",
            "method": "notifications/progress",
            "params": {
                "progressToken": token,
                "progress": beats,
                "message": "Waiting for Biel.ai",
            },
        }
        return b"event: message\r\ndata: %b\r\n\r\n" % json.dumps(notification).encode()

    async def write(self, body, *, more_body):
        await self._send(
            {"type": "http.response.body", "body": body, "more_body": more_body}
        )
