"""Development transport: call Meko through a local vault-backed client.

Development runs hold no credential. This transport shells out to a local
MCP client (one command: call-tool --name <tool> --arguments-file <path>,
the result JSON on stdout) whose own registered connection carries the
credential through a surrogate exchange. The real key never appears in
this project, its config, its arguments, or its logs -- the arguments
file carries tool arguments only, and is deleted after each call.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from .base import MekoError, payload_from_result

DEFAULT_CLIENT = os.path.expanduser(
    "~/workspace/custom-connectors/custom.meko/bin/client.py"
)


class DevClientTransport:
    def __init__(self, client_path: str = None, timeout: int = 180):
        self._client = Path(
            client_path or os.environ.get("NSTW_DEV_CLIENT") or DEFAULT_CLIENT
        )
        if not self._client.exists():
            raise MekoError(f"dev client not found at {client_path}")
        self._timeout = timeout

    def call(self, tool: str, arguments: dict) -> dict:
        handle, path = tempfile.mkstemp(suffix=".json", prefix="nstw-args-")
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as file:
                json.dump(arguments, file)
            try:
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(self._client),
                        "call-tool",
                        "--name",
                        tool,
                        "--arguments-file",
                        path,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=self._timeout,
                )
            except subprocess.TimeoutExpired:
                raise MekoError(
                    f"dev client timed out after {self._timeout}s on {tool}; "
                    "check any write before retrying"
                ) from None
        finally:
            os.unlink(path)
        result = None
        if proc.stdout.strip():
            try:
                result = json.loads(proc.stdout)
            except json.JSONDecodeError:
                result = None
        if isinstance(result, dict):
            # A result object is authoritative either way: payload_from_result
            # raises MekoToolError itself when isError is set.
            return payload_from_result(result, tool)
        stderr = proc.stderr.strip()
        raise MekoError(
            f"dev client failed for {tool} (exit {proc.returncode}): {stderr[:500]}"
        )
