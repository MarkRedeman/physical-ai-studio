# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""MCP tools exposing Studio's live OpenAPI specification and authenticated loopback REST calls."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import httpx

if TYPE_CHECKING:
    from collections.abc import Callable

    from mcp.server.mcpserver import MCPServer

_ALLOWED_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE"})
_BLOCKED_PREFIXES = ("/api/mcp", "/api/agents")


def filter_openapi_spec(
    spec: dict[str, Any],
    *,
    path_filter: str | None = None,
    schema_filter: str | None = None,
    include_schemas: bool = True,
) -> dict[str, Any]:
    """Return a context-friendly slice of Studio's OpenAPI specification."""
    all_paths: dict[str, Any] = spec.get("paths") or {}
    all_schemas: dict[str, Any] = (spec.get("components") or {}).get("schemas") or {}

    if not path_filter and not schema_filter:
        # Compact route index so small models can discover endpoints without blowing context.
        index = {
            path: {
                method.upper(): (op.get("summary") or "")
                for method, op in methods.items()
                if isinstance(op, dict) and method.lower() in {"get", "post", "put", "patch", "delete"}
            }
            for path, methods in all_paths.items()
            if isinstance(methods, dict)
        }
        return {
            "title": (spec.get("info") or {}).get("title", "Physical AI Studio"),
            "version": (spec.get("info") or {}).get("version", ""),
            "path_count": len(index),
            "schema_count": len(all_schemas),
            "paths_index": index,
            "hint": "Pass path_filter (e.g. '/environments') or schema_filter (e.g. 'Environment') for full details.",
        }

    matched_paths: dict[str, Any] = {}
    if path_filter:
        needle = path_filter.lower()
        for path, methods in all_paths.items():
            if needle in path.lower():
                matched_paths[path] = methods

    matched_schemas: dict[str, Any] = {}
    if include_schemas:
        if schema_filter:
            s_needle = schema_filter.lower()
            for name, schema in all_schemas.items():
                if s_needle in name.lower():
                    matched_schemas[name] = schema
        elif matched_paths:
            # Auto-include schemas directly referenced by matched paths.
            serialized = str(matched_paths)
            for name, schema in all_schemas.items():
                if f"#/components/schemas/{name}" in serialized:
                    matched_schemas[name] = schema

    return {
        "paths": matched_paths,
        "schemas": matched_schemas,
    }


def _invalidation_targets_for_path(path: str) -> list[str]:
    targets: list[str] = []
    if "/robots" in path:
        targets.append("robots")
    if "/cameras" in path:
        targets.append("cameras")
    if "/environments" in path:
        targets.append("environments")
    if path.rstrip("/") == "/api/projects":
        targets.append("projects")
    return targets


def register_openapi_tools(
    mcp: MCPServer,
    *,
    get_openapi_spec_fn: Callable[[], dict[str, Any]] | None,
    api_base_url: str,
    notify_invalidate: Callable[[list[str]], None] | None = None,
) -> None:
    """Register `get_openapi_spec` and `call_studio_api` on *mcp*."""

    @mcp.tool()
    async def get_openapi_spec(
        path_filter: str | None = None,
        schema_filter: str | None = None,
        include_schemas: bool = True,
    ) -> dict[str, Any]:
        """Inspect Physical AI Studio's live OpenAPI specification (endpoints and Pydantic schemas).

        Call without filters for a compact index of all endpoints, or pass `path_filter` (e.g. '/environments')
        and/or `schema_filter` (e.g. 'Environment', 'Teleoperator') for full request/response schemas.
        """
        if get_openapi_spec_fn is None:
            return {"error": "OpenAPI spec provider is not available."}
        return filter_openapi_spec(
            get_openapi_spec_fn(),
            path_filter=path_filter,
            schema_filter=schema_filter,
            include_schemas=include_schemas,
        )

    @mcp.tool()
    async def call_studio_api(
        method: str,
        path: str,
        query: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Call a Physical AI Studio REST API endpoint directly on localhost.

        Inspect `get_openapi_spec` first to confirm the exact path and request body schema.

        Args:
            method: HTTP method (GET, POST, PUT, PATCH, DELETE).
            path: API path starting with '/api/' (e.g. '/api/projects/{project_id}/environments').
            query: Optional query string parameters.
            body: Optional JSON request body for POST/PUT/PATCH.
        """
        upper_method = method.strip().upper()
        if upper_method not in _ALLOWED_METHODS:
            return {"ok": False, "error": f"Unsupported HTTP method '{method}'. Use one of {sorted(_ALLOWED_METHODS)}."}

        cleaned_path = path.strip()
        if not cleaned_path.startswith("/api/") or ".." in cleaned_path:
            return {"ok": False, "error": "Path must start with '/api/' and must not contain '..'."}
        if any(cleaned_path.startswith(prefix) for prefix in _BLOCKED_PREFIXES):
            return {"ok": False, "error": f"Calling '{cleaned_path}' via call_studio_api is not allowed."}

        url = f"{api_base_url.rstrip('/')}{cleaned_path}"
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.request(
                    upper_method,
                    url,
                    params=query or None,
                    json=body if upper_method in {"POST", "PUT", "PATCH"} else None,
                )
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

        try:
            parsed_body: Any = response.json()
        except Exception:
            parsed_body = response.text[:4000]

        if response.is_success and upper_method != "GET" and notify_invalidate is not None:
            targets = _invalidation_targets_for_path(cleaned_path)
            if targets:
                notify_invalidate(targets)

        return {
            "ok": response.is_success,
            "status_code": response.status_code,
            "body": parsed_body,
        }
