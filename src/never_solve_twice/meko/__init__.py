"""The Meko layer: two transports behind one interface.

A transport takes a tool name and an arguments dict and returns the tool's
payload as a dict. Transports raise MekoError on transport failure and
MekoToolError when the server itself reports an error -- Meko returns some
errors as ordinary result text, and those are detected here, never passed
downstream as if they were data.

- DirectHttpTransport speaks MCP to the hosted server with an API key from
  the environment. It is the transport the public setup documents.
- DevClientTransport shells out to a local MCP client that holds the
  credential in a vault. Development runs use it, so the real key never
  appears in this project, its config, or its logs.
"""

from .base import MekoError, MekoToolError, payload_from_result
from .direct import DirectHttpTransport
from .dev import DevClientTransport

__all__ = [
    "MekoError",
    "MekoToolError",
    "payload_from_result",
    "DirectHttpTransport",
    "DevClientTransport",
]
