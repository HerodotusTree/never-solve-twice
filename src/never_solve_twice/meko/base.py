"""Transport base: the interface, the errors, and result decoding.

An MCP tools/call result carries its payload as JSON text inside the
content list. Meko also returns some failures as ordinary result text
shaped like {"error": ..., "detail": ...} with isError unset -- decoding
lives here, shared by both transports, so an error object can never be
mistaken for data downstream.
"""

from __future__ import annotations

import json


class MekoError(RuntimeError):
    """A transport-level failure: no trustworthy result exists."""


class MekoToolError(MekoError):
    """The server reported an error for one tool call."""

    def __init__(self, tool: str, payload_text: str):
        super().__init__(f"{tool}: server error: {payload_text}")
        self.tool = tool
        self.payload_text = payload_text


def payload_from_result(result, tool: str) -> dict:
    """Extract the payload dict from an MCP tools/call result."""
    if not isinstance(result, dict):
        raise MekoError(f"{tool}: result was not an object")
    texts = [
        item.get("text", "")
        for item in result.get("content", [])
        if isinstance(item, dict) and item.get("type") == "text"
    ]
    if result.get("isError"):
        raise MekoToolError(tool, texts[0] if texts else json.dumps(result)[:500])
    if not texts:
        structured = result.get("structuredContent")
        if isinstance(structured, dict):
            return structured
        raise MekoError(f"{tool}: result carried no text content")
    text = texts[0]
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return {"text": text}
    if isinstance(payload, dict) and "error" in payload:
        raise MekoToolError(tool, text)
    if isinstance(payload, dict):
        return payload
    return {"value": payload}
