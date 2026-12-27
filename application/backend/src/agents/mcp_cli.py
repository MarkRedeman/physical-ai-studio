# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""CLI client for invoking Physical AI Studio MCP tools from harnesses that do not wire ACP mcpServers."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

import httpx


def _mcp_headers(token: str) -> dict[str, str]:
    return {
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {token}",
    }


def list_mcp_tools(url: str, token: str, client: httpx.Client | None = None) -> list[dict[str, Any]]:
    """Return the list of tools exposed by the Studio MCP server."""
    payload = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    if client is not None:
        resp = client.post(url, headers=_mcp_headers(token), json=payload)
    else:
        with httpx.Client(timeout=30.0) as owned:
            resp = owned.post(url, headers=_mcp_headers(token), json=payload)
    resp.raise_for_status()
    data = resp.json()
    return list(data.get("result", {}).get("tools", []))


def call_mcp_tool(
    url: str,
    token: str,
    name: str,
    arguments: dict[str, Any],
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Invoke a single Studio MCP tool by name and return its JSON-RPC result."""
    payload = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    }
    if client is not None:
        resp = client.post(url, headers=_mcp_headers(token), json=payload)
    else:
        with httpx.Client(timeout=120.0) as owned:
            resp = owned.post(url, headers=_mcp_headers(token), json=payload)
    resp.raise_for_status()
    return dict(resp.json().get("result", {}))


def main() -> None:
    """CLI entrypoint for `python -m agents.mcp_cli`."""
    parser = argparse.ArgumentParser(description="Call Physical AI Studio MCP tools")
    parser.add_argument("--url", default=os.environ.get("STUDIO_MCP_URL", ""), help="Studio MCP HTTP URL")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List available Studio MCP tools")
    call_parser = sub.add_parser("call", help="Invoke a Studio MCP tool")
    call_parser.add_argument("tool_name", help="Name of the MCP tool")
    call_parser.add_argument("arguments", nargs="?", default="{}", help="JSON object of tool arguments")

    args = parser.parse_args()
    token = os.environ.get("STUDIO_MCP_TOKEN", "")
    if not args.url or not token:
        sys.stderr.write("STUDIO_MCP_URL and STUDIO_MCP_TOKEN must be set.\n")
        sys.exit(2)

    if args.command == "list":
        tools = list_mcp_tools(args.url, token)
        sys.stdout.write(json.dumps(tools, indent=2) + "\n")
        return

    parsed_args = json.loads(args.arguments)
    if not isinstance(parsed_args, dict):
        sys.stderr.write("Tool arguments must be a JSON object.\n")
        sys.exit(2)

    result = call_mcp_tool(args.url, token, args.tool_name, parsed_args)
    sys.stdout.write(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
