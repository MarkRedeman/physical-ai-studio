# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Minimal stdio-to-HTTP bridge for ACP agents that only support stdio MCP servers."""

from __future__ import annotations

import argparse
import os
import sys

import httpx


def run_bridge(url: str, token: str) -> None:
    """Forward newline-delimited JSON-RPC messages from stdin to Studio's HTTP MCP endpoint."""
    headers = {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
    }
    with httpx.Client(timeout=120.0) as client:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                response = client.post(url, headers=headers, content=line.encode("utf-8"))
                body = response.text.strip()
                if body:
                    sys.stdout.write(body + "\n")
                    sys.stdout.flush()
            except Exception as exc:
                sys.stderr.write(f"Studio MCP stdio bridge error: {exc}\n")
                sys.stderr.flush()


def main() -> None:
    """CLI entrypoint for `python -m agents.mcp_stdio_bridge`."""
    parser = argparse.ArgumentParser(description="Studio MCP stdio-to-HTTP bridge")
    parser.add_argument("--url", required=True, help="Studio Streamable HTTP MCP URL")
    args = parser.parse_args()
    token = os.environ.get("STUDIO_MCP_TOKEN", "")
    run_bridge(url=args.url, token=token)


if __name__ == "__main__":
    main()
