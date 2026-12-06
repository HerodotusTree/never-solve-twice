"""Direct HTTP transport: MCP over HTTPS to the hosted Meko server.

The API key is read from the MEKO_API_KEY environment variable and sent
as an Authorization bearer header. The key is never written to disk, to
logs, or into any record this project produces.

Speaks the streamable-HTTP shape of the Model Context Protocol: an
initialize handshake, the initialized notification, then tools/call, with
the server session header carried between requests. Responses may be a
single JSON message or an event stream; both are decoded.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from .base import MekoError, payload_from_result

DEFAULT_ENDPOINT = "https://mcp.mekodata.ai/mcp"
PROTOCOL_VERSION = "2025-03-26"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise MekoError("MCP endpoint redirected; refusing to follow with a credential")


class DirectHttpTransport:
    def __init__(self, endpoint: str = DEFAULT_ENDPOINT, api_key=None, timeout=60):
        key = api_key if api_key is not None else os.environ.get("MEKO_API_KEY")
        if not key:
            raise MekoError(
                "MEKO_API_KEY is not set; the direct transport needs the "
                "Meko API key in its environment"
            )
        self._endpoint = endpoint
        self._key = key
        self._timeout = timeout
        self._opener = urllib.request.build_opener(_NoRedirect())
        self._session = None
        self._sequence = 0
        self._initialized = False

    def _send(self, method, params, notification=False):
        self._sequence += 1
        request_id = None if notification else self._sequence
        body = {"jsonrpc": "2.0", "method": method, "params": params}
        if request_id is not None:
            body["id"] = request_id
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "Authorization": f"Bearer {self._key}",
            "MCP-Protocol-Version": PROTOCOL_VERSION,
        }
        if self._session:
            headers["Mcp-Session-Id"] = self._session
        request = urllib.request.Request(
            self._endpoint, data=json.dumps(body).encode(), headers=headers, method="POST"
        )
        try:
            with self._opener.open(request, timeout=self._timeout) as response:
                session = response.headers.get("Mcp-Session-Id")
                if session:
                    self._session = session
                if notification:
                    return None
                return self._read_result(response, request_id)
        except urllib.error.HTTPError as error:
            raise MekoError(
                f"MCP returned HTTP {error.code}; the operation was not replayed"
            ) from None
        except (urllib.error.URLError, TimeoutError, OSError):
            raise MekoError(
                "MCP request did not complete; check any write before retrying"
            ) from None

    def _read_result(self, response, request_id):
        content_type = response.headers.get_content_type()
        if content_type == "application/json":
            return self._decode(response.read(), request_id)
        if content_type != "text/event-stream":
            raise MekoError("MCP returned an unsupported content type")
        data = []
        while True:
            line = response.readline()
            if not line:
                raise MekoError("MCP event stream ended before the matching result")
            line = line.rstrip(b"\r\n")
            if line.startswith(b"data:"):
                data.append(line[5:].lstrip(b" "))
            elif not line and data:
                result = self._decode(b"\n".join(data), request_id)
                data.clear()
                if result is not None:
                    return result

    @staticmethod
    def _decode(payload, request_id):
        message = json.loads(payload)
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            raise MekoError("MCP returned an invalid JSON-RPC message")
        if message.get("id") != request_id:
            return None
        if "error" in message:
            raise MekoError("MCP returned a JSON-RPC error; the operation was not replayed")
        if not isinstance(message.get("result"), dict):
            raise MekoError("MCP returned no result object")
        return message["result"]

    def _initialize(self):
        result = self._send(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "never-solve-twice", "version": "0.1.0"},
            },
        )
        if not isinstance(result, dict) or "protocolVersion" not in result:
            raise MekoError("MCP server did not complete the initialize handshake")
        self._send("notifications/initialized", {}, notification=True)
        self._initialized = True

    def call(self, tool: str, arguments: dict) -> dict:
        if not self._initialized:
            self._initialize()
        result = self._send("tools/call", {"name": tool, "arguments": arguments})
        return payload_from_result(result, tool)
