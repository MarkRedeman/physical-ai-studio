# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Project-scoped MCP server exposing Physical AI Studio tools to ACP agents."""

from __future__ import annotations

import os
from collections import deque
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from loguru import logger
from mcp.server.mcpserver import MCPServer
from serial.tools import list_ports
from starlette.responses import JSONResponse

from api.camera_catalog import discover_cameras as probe_catalog_cameras
from db import get_async_db_session_ctx
from plugins.catalog_registry import get_camera_catalog_registry, get_robot_catalog_registry
from robots.robot_service import RobotService
from schemas.environment import Environment
from schemas.project_camera import CameraAdapter
from schemas.robot import RobotAdapter
from services.camera_claims import CameraClaimRegistry
from services.environment_service import EnvironmentService
from services.log_service import STATIC_SOURCES
from services.project_camera_service import ProjectCameraService
from services.project_service import ProjectService
from settings import Settings, get_settings

if TYPE_CHECKING:
    from pathlib import Path

    from starlette.types import ASGIApp, Receive, Scope, Send


@dataclass(frozen=True, slots=True)
class StudioMcpContext:
    """Per-request context resolved from the session's bearer token."""

    project_id: UUID
    session_id: str


_current_ctx: ContextVar[StudioMcpContext | None] = ContextVar("studio_mcp_ctx", default=None)

TokenResolver = Callable[[str], StudioMcpContext | None]
InvalidateCallback = Callable[[str, list[str]], None]


def _require_ctx() -> StudioMcpContext:
    ctx = _current_ctx.get()
    if ctx is None:
        raise RuntimeError("Missing Studio MCP request context")
    return ctx


def _read_tail_lines(path: Path, limit: int) -> list[str]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        return [line.rstrip("\r\n") for line in deque(fh, maxlen=limit)]


def _register_diagnostic_tools(
    mcp: MCPServer,
    *,
    camera_claim_registry: CameraClaimRegistry | None,
    settings: Settings,
) -> None:
    @mcp.tool()
    async def get_project_overview() -> dict[str, Any]:
        """Return the active project's metadata, robots (with online/offline status), cameras, and environments."""
        ctx = _require_ctx()
        robot_registry = get_robot_catalog_registry()
        async with get_async_db_session_ctx() as db:
            project = await ProjectService(db).get_project_by_id(ctx.project_id)
            robots = await RobotService(db, robot_registry).find_online_robots(ctx.project_id)
            cameras = await ProjectCameraService(db, robot_registry).get_camera_list(ctx.project_id)
            environments = await EnvironmentService(db, robot_registry).get_environment_list(ctx.project_id)

        return {
            "project": project.model_dump(mode="json"),
            "robots": [r.model_dump(mode="json") for r in robots],
            "cameras": [c.model_dump(mode="json") for c in cameras],
            "environments": [e.model_dump(mode="json") for e in environments],
        }

    @mcp.tool()
    async def list_robot_catalog() -> list[dict[str, Any]]:
        """List all installed robot types and their payload JSON schemas for robot creation."""
        registry = get_robot_catalog_registry()
        return [
            {
                "type": definition.type,
                "display_name": definition.display_name,
                "role": getattr(definition, "role", None),
                "payload_schema": (
                    definition.robot_payload.model_json_schema() if definition.robot_payload is not None else None
                ),
            }
            for definition in registry.list_definitions()
        ]

    @mcp.tool()
    async def list_camera_catalog() -> list[dict[str, Any]]:
        """List all installed camera drivers and their payload JSON schemas for camera creation."""
        registry = get_camera_catalog_registry()
        return [
            {
                "driver": definition.type,
                "display_name": definition.display_name,
                "discoverable": definition.probe is not None,
                "payload_schema": (
                    definition.camera_payload.model_json_schema() if definition.camera_payload is not None else None
                ),
            }
            for definition in registry.list_definitions()
        ]

    @mcp.tool()
    async def discover_cameras(include_in_use: bool = True) -> dict[str, Any]:
        """Probe locally attached cameras across all installed drivers and report any active claims."""
        registry = get_camera_catalog_registry()
        discovered: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
        for definition in registry.list_definitions():
            try:
                cams = await probe_catalog_cameras(definition, only_usable=not include_in_use)
                discovered.extend(cam.model_dump(mode="json") for cam in cams)
            except Exception as exc:
                logger.warning("MCP camera discovery failed for {}: {}", definition.type, exc)
                errors.append({"driver": definition.type, "error": str(exc)})

        active_claims = len(camera_claim_registry._claims) if camera_claim_registry is not None else 0
        return {
            "cameras": discovered,
            "probe_errors": errors,
            "active_camera_claims": active_claims,
        }

    @mcp.tool()
    async def discover_serial_ports() -> list[dict[str, Any]]:
        """List local USB/serial ports with device paths, VID/PID, serial numbers, and read/write permissions."""
        ports: list[dict[str, Any]] = []
        for port in list_ports.comports():
            ttys_suffix = port.device.removeprefix("/dev/ttyS")
            if ttys_suffix[:1].isdigit():
                continue
            ports.append(
                {
                    "device": port.device,
                    "description": port.description,
                    "hwid": port.hwid,
                    "vid": port.vid,
                    "pid": port.pid,
                    "serial_number": getattr(port, "serial_number", None),
                    "manufacturer": getattr(port, "manufacturer", None),
                    "readable": os.access(port.device, os.R_OK),
                    "writable": os.access(port.device, os.W_OK),
                }
            )
        return ports

    @mcp.tool()
    async def get_recent_logs(source: str = "application", lines: int = 80) -> dict[str, Any]:
        """Read the most recent lines from a Studio log file (application, robot-control, training, inference)."""
        clamped_lines = max(1, min(lines, 300))
        static_source = STATIC_SOURCES.get(source)
        if static_source is None:
            return {
                "error": f"Unknown log source {source!r}. Available: {sorted(STATIC_SOURCES.keys())}",
                "lines": [],
            }
        log_path = settings.log_dir / static_source.filename
        return {
            "source": source,
            "path": str(log_path),
            "exists": log_path.is_file(),
            "lines": _read_tail_lines(log_path, clamped_lines),
        }


def _register_setup_tools(mcp: MCPServer, *, on_invalidate: InvalidateCallback | None) -> None:
    def _notify_invalidate(resources: list[str]) -> None:
        if on_invalidate is not None:
            ctx = _current_ctx.get()
            if ctx is not None:
                on_invalidate(ctx.session_id, resources)

    @mcp.tool()
    async def create_robot(name: str, robot_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Create a new robot in the active project. Check list_robot_catalog first for valid robot_type and payload."""
        ctx = _require_ctx()
        robot_registry = get_robot_catalog_registry()
        robot = RobotAdapter.validate_python(
            {
                "id": uuid4(),
                "name": name,
                "type": robot_type,
                "payload": payload,
            }
        )
        async with get_async_db_session_ctx() as db:
            created = await RobotService(db, robot_registry).create_robot(ctx.project_id, robot)
        _notify_invalidate(["robots"])
        return created.model_dump(mode="json")

    @mcp.tool()
    async def create_camera(
        name: str,
        driver: str,
        payload: dict[str, Any],
        fingerprint: dict[str, Any] | None = None,
        hardware_name: str | None = None,
    ) -> dict[str, Any]:
        """Create a new camera in the active project. Check list_camera_catalog and discover_cameras first."""
        ctx = _require_ctx()
        robot_registry = get_robot_catalog_registry()
        camera = CameraAdapter.validate_python(
            {
                "id": uuid4(),
                "name": name,
                "driver": driver,
                "fingerprint": fingerprint,
                "hardware_name": hardware_name,
                "payload": payload,
            }
        )
        async with get_async_db_session_ctx() as db:
            created = await ProjectCameraService(db, robot_registry).create_camera(ctx.project_id, camera)
        _notify_invalidate(["cameras"])
        return created.model_dump(mode="json")

    @mcp.tool()
    async def create_environment(
        name: str,
        robots: list[dict[str, Any]],
        cameras: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Create a new environment linking robots (with tele_operator) and cameras in the active project."""
        ctx = _require_ctx()
        robot_registry = get_robot_catalog_registry()
        environment = Environment.model_validate(
            {
                "id": uuid4(),
                "name": name,
                "robots": robots,
                "cameras": cameras or [],
            }
        )
        async with get_async_db_session_ctx() as db:
            created = await EnvironmentService(db, robot_registry).create_environment(ctx.project_id, environment)
        _notify_invalidate(["environments"])
        return created.model_dump(mode="json")


def create_studio_mcp_server(
    *,
    camera_claim_registry: CameraClaimRegistry | None = None,
    on_invalidate: InvalidateCallback | None = None,
    settings: Settings | None = None,
) -> MCPServer:
    """Build the Physical AI Studio MCP server with project setup and diagnostic tools."""
    resolved_settings = settings or get_settings()
    mcp = MCPServer(
        name="physicalai-studio",
        instructions=(
            "Tools for inspecting, diagnosing, and configuring the active Physical AI Studio project "
            "(robots, cameras, environments, local hardware, and logs)."
        ),
    )
    _register_diagnostic_tools(mcp, camera_claim_registry=camera_claim_registry, settings=resolved_settings)
    _register_setup_tools(mcp, on_invalidate=on_invalidate)
    return mcp


class AuthenticatedMcpAsgiApp:
    """ASGI wrapper that enforces per-session bearer auth and binds StudioMcpContext."""

    def __init__(self, inner_app: ASGIApp, resolve_token: TokenResolver) -> None:
        self._inner_app = inner_app
        self._resolve_token = resolve_token

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._inner_app(scope, receive, send)
            return

        auth_header: str | None = None
        for key, value in scope.get("headers", []):
            if key.lower() == b"authorization":
                auth_header = value.decode("latin1")
                break

        token = ""
        if auth_header and auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()

        ctx = self._resolve_token(token) if token else None
        if ctx is None:
            response = JSONResponse({"detail": "Invalid or expired MCP session token"}, status_code=401)
            await response(scope, receive, send)
            return

        reset_token = _current_ctx.set(ctx)
        try:
            await self._inner_app(scope, receive, send)
        finally:
            _current_ctx.reset(reset_token)
