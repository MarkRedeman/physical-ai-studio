# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Project-scoped MCP server exposing Physical AI Studio tools to ACP agents."""

from __future__ import annotations

import json
import os
from collections import deque
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

from loguru import logger
from mcp.server.mcpserver import MCPServer
from serial.tools import list_ports
from starlette.responses import JSONResponse

from agents.mcp_tools_analysis import register_analysis_tools
from agents.mcp_tools_docs import register_docs_tools
from agents.mcp_tools_openapi import register_openapi_tools
from api.camera_catalog import discover_cameras as probe_catalog_cameras
from core.logging.utils import get_job_logs_path
from db import get_async_db_session_ctx
from plugins.catalog_registry import get_camera_catalog_registry, get_robot_catalog_registry
from robots.robot_service import RobotService
from schemas import Project
from schemas.environment import Environment
from schemas.project_camera import CameraAdapter
from schemas.robot import RobotAdapter, UnavailableRobot
from services.camera_claims import CameraClaimRegistry
from services.environment_service import EnvironmentService
from services.log_service import STATIC_SOURCES
from services.project_camera_service import ProjectCameraService
from services.project_service import ProjectService
from settings import Settings, get_settings
from utils.serial_robot_tools import RobotConnectionManager

if TYPE_CHECKING:
    from starlette.types import ASGIApp, Receive, Scope, Send

    from runtime_session.registry import RuntimeSessionRegistry
    from services.simulation_manager import SimulationManager


@dataclass(frozen=True, slots=True)
class StudioMcpContext:
    """Per-request context resolved from the session's bearer token."""

    project_id: UUID | None
    session_id: str


_current_ctx: ContextVar[StudioMcpContext | None] = ContextVar("studio_mcp_ctx", default=None)

TokenResolver = Callable[[str], StudioMcpContext | None]
InvalidateCallback = Callable[[str, list[str]], None]


def _require_ctx() -> StudioMcpContext:
    ctx = _current_ctx.get()
    if ctx is None:
        raise RuntimeError("Missing Studio MCP request context")
    return ctx


def _require_project_id(project_id_override: str | None = None) -> UUID:
    if project_id_override:
        return UUID(project_id_override)
    ctx = _require_ctx()
    if ctx.project_id is None:
        raise ValueError(
            "No project is currently active in this session. Call list_projects or create_project first, "
            "or open a project in Physical AI Studio."
        )
    return ctx.project_id


def _tool_error(exc: Exception, *, expected_schema: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a structured, actionable error dict so FastMCP never swallows exception details."""
    result: dict[str, Any] = {
        "ok": False,
        "error": str(exc),
        "error_type": type(exc).__name__,
        "retryable": False,
    }
    if expected_schema is not None:
        result["expected_schema"] = expected_schema
    return result


def _read_tail_lines(path: Path, limit: int) -> list[str]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        return [line.rstrip("\r\n") for line in deque(fh, maxlen=limit)]


def _register_diagnostic_tools(
    mcp: MCPServer,
    *,
    camera_claim_registry: CameraClaimRegistry | None,
) -> None:
    @mcp.tool()
    async def list_projects() -> list[dict[str, Any]]:
        """List all projects in Physical AI Studio."""
        _require_ctx()
        async with get_async_db_session_ctx() as db:
            projects = await ProjectService(db).get_project_list()
        return [p.model_dump(mode="json") for p in projects]

    @mcp.tool()
    async def get_project_overview(project_id: str | None = None) -> dict[str, Any]:
        """Return a project's metadata, robots (with online/offline status), cameras, and environments."""
        pid = _require_project_id(project_id)
        robot_registry = get_robot_catalog_registry()
        async with get_async_db_session_ctx() as db:
            project = await ProjectService(db).get_project_by_id(pid)
            robots = await RobotService(db, robot_registry).find_online_robots(pid)
            cameras = await ProjectCameraService(db, robot_registry).get_camera_list(pid)
            environments = await EnvironmentService(db, robot_registry).get_environment_list(pid)

        base = f"/projects/{pid}"
        return {
            "project": project.model_dump(mode="json"),
            "robots": [r.model_dump(mode="json") for r in robots],
            "cameras": [c.model_dump(mode="json") for c in cameras],
            "environments": [e.model_dump(mode="json") for e in environments],
            "app_links": {
                "robots": f"{base}/robots",
                "new_robot": f"{base}/robots/new",
                "cameras": f"{base}/cameras",
                "new_camera": f"{base}/cameras/new",
                "environments": f"{base}/environments",
                "new_environment": f"{base}/environments/new",
                "datasets": f"{base}/datasets",
                "models": f"{base}/models",
            },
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


def _register_log_tools(mcp: MCPServer, *, settings: Settings) -> None:
    @mcp.tool()
    async def list_log_sources() -> list[dict[str, Any]]:
        """List available Studio application, worker, and recent job log sources."""
        sources: list[dict[str, Any]] = []
        for source_id, static_src in STATIC_SOURCES.items():
            path = settings.log_dir / static_src.filename
            sources.append(
                {
                    "id": source_id,
                    "name": static_src.name,
                    "type": static_src.type,
                    "exists": path.is_file(),
                    "size_bytes": path.stat().st_size if path.is_file() else 0,
                }
            )
        if settings.log_dir.is_dir():
            job_logs = sorted(
                settings.log_dir.glob("job-*.log"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )[:15]
            for job_path in job_logs:
                sources.append(
                    {
                        "id": job_path.stem,
                        "name": f"Job log ({job_path.stem})",
                        "type": "job",
                        "exists": True,
                        "size_bytes": job_path.stat().st_size,
                    }
                )
        return sources

    @mcp.tool()
    async def get_recent_logs(
        source: str = "application",
        lines: int = 100,
        query: str | None = None,
        level: str | None = None,
    ) -> dict[str, Any]:
        """Read recent lines from a Studio log file (application, robot-control, training, inference, or job-<id>).

        Args:
            source: Log source id (call `list_log_sources` to see available sources).
            lines: Maximum number of matching lines to return (1-300).
            query: Optional case-insensitive substring filter.
            level: Optional log level filter (e.g. 'ERROR', 'WARNING', 'INFO').
        """
        clamped_lines = max(1, min(lines, 300))
        static_source = STATIC_SOURCES.get(source)
        if static_source is not None:
            log_path = settings.log_dir / static_source.filename
        elif source.startswith("job-"):
            log_path = Path(get_job_logs_path(source.removeprefix("job-")))
        else:
            return {
                "error": f"Unknown log source {source!r}. Available static sources: {sorted(STATIC_SOURCES.keys())}",
                "lines": [],
            }

        if not log_path.is_file():
            return {"source": source, "path": str(log_path), "exists": False, "lines": []}

        # Read a larger tail window when filtering so matches aren't missed.
        window = clamped_lines * 10 if (query or level) else clamped_lines
        raw_lines = _read_tail_lines(log_path, min(window, 5000))
        q_lower = query.lower() if query else None
        lvl_upper = level.upper() if level else None
        filtered = [
            line
            for line in raw_lines
            if (q_lower is None or q_lower in line.lower()) and (lvl_upper is None or lvl_upper in line.upper())
        ]
        return {
            "source": source,
            "path": str(log_path),
            "exists": True,
            "total_matched": len(filtered),
            "lines": filtered[-clamped_lines:],
        }


def _register_robot_diagnostic_tool(
    mcp: MCPServer,
    *,
    runtime_session_registry: RuntimeSessionRegistry | None,
) -> None:
    @mcp.tool()
    async def diagnose_robot_connection(robot_id: str, project_id: str | None = None) -> dict[str, Any]:
        """Run non-actuating connection diagnostics on a configured robot (probe, serial permissions, locks)."""
        try:
            pid = _require_project_id(project_id)
            rid = UUID(robot_id)
            robot_registry = get_robot_catalog_registry()
            async with get_async_db_session_ctx() as db:
                robot = await RobotService(db, robot_registry).get_robot_by_id(pid, rid)
        except Exception as exc:
            return _tool_error(exc)

        if isinstance(robot, UnavailableRobot):
            return {
                "robot_id": str(rid),
                "name": robot.name,
                "type": robot.type,
                "online": False,
                "issues": [f"Plugin for robot type '{robot.type}' is not installed."],
            }

        definition = robot_registry.get_definition(robot.type)
        manager = RobotConnectionManager()
        await manager.find_robots()
        is_online = False
        probe_error: str | None = None
        if definition is not None and definition.probe is not None:
            try:
                is_online = await definition.probe.is_online(robot.payload, manager)
            except Exception as exc:
                probe_error = str(exc)

        payload_dict = robot.payload.model_dump(mode="json") if hasattr(robot.payload, "model_dump") else {}
        serial_check: dict[str, Any] | None = None
        port_path = payload_dict.get("port") or payload_dict.get("connection_string")
        if isinstance(port_path, str) and port_path.startswith("/dev/"):
            serial_check = {
                "device": port_path,
                "exists": os.path.exists(port_path),
                "readable": os.access(port_path, os.R_OK),
                "writable": os.access(port_path, os.W_OK),
            }

        held_by_session: str | None = None
        if runtime_session_registry is not None and rid in runtime_session_registry._robots:
            held_by_session = runtime_session_registry._robots[rid].id

        issues: list[str] = []
        if probe_error:
            issues.append(f"Probe raised an error: {probe_error}")
        if serial_check and not serial_check["exists"]:
            issues.append(f"Serial device {port_path} does not exist. Check USB cable or rescan ports.")
        elif serial_check and (not serial_check["readable"] or not serial_check["writable"]):
            issues.append(f"Insufficient permissions on {port_path}. Add user to the 'dialout' group or check udev.")
        if held_by_session:
            issues.append(f"Robot is currently in use by active runtime session '{held_by_session}'.")
        if not is_online and not issues:
            issues.append("Robot probe reported offline; verify power, port/address, and matching transport name.")

        return {
            "robot_id": str(rid),
            "name": robot.name,
            "type": robot.type,
            "online": is_online,
            "payload": payload_dict,
            "serial_check": serial_check,
            "held_by_runtime_session": held_by_session,
            "discovered_serial_ports": [p.model_dump(mode="json") for p in manager.robots],
            "issues": issues,
            "app_links": {
                "robot": f"/projects/{pid}/robots/{rid}",
                "edit_robot": f"/projects/{pid}/robots/{rid}/edit",
            },
        }


def _register_camera_diagnostic_tool(
    mcp: MCPServer,
    *,
    camera_claim_registry: CameraClaimRegistry | None,
) -> None:
    @mcp.tool()
    async def diagnose_camera_connection(camera_id: str, project_id: str | None = None) -> dict[str, Any]:
        """Diagnose a configured camera's hardware availability, fingerprint match, and active claims."""
        try:
            pid = _require_project_id(project_id)
            cid = UUID(camera_id)
            robot_registry = get_robot_catalog_registry()
            camera_registry = get_camera_catalog_registry()
            async with get_async_db_session_ctx() as db:
                camera = await ProjectCameraService(db, robot_registry).get_camera_by_id(pid, cid)
        except Exception as exc:
            return _tool_error(exc)

        definition = camera_registry.get_definition(camera.driver)
        if definition is None:
            return {
                "camera_id": str(cid),
                "name": camera.name,
                "driver": camera.driver,
                "available": False,
                "issues": [f"Camera driver '{camera.driver}' is not installed."],
            }

        discovered: list[dict[str, Any]] = []
        probe_error: str | None = None
        try:
            cams = await probe_catalog_cameras(definition, only_usable=False)
            discovered = [c.model_dump(mode="json") for c in cams]
        except Exception as exc:
            probe_error = str(exc)

        matched = [c for c in discovered if camera.fingerprint and c.get("fingerprint") == camera.fingerprint]
        active_claims = len(camera_claim_registry._claims) if camera_claim_registry is not None else 0

        issues: list[str] = []
        if probe_error:
            issues.append(f"Camera probe failed: {probe_error}")
        if camera.fingerprint is None:
            issues.append("Camera has no hardware fingerprint saved; reselect a discovered device.")
        elif not matched and definition.probe is not None:
            issues.append("Configured camera fingerprint was not found among currently attached devices.")

        return {
            "camera_id": str(cid),
            "name": camera.name,
            "driver": camera.driver,
            "fingerprint": camera.fingerprint,
            "matched_device": matched[0] if matched else None,
            "discovered_count": len(discovered),
            "active_camera_claims": active_claims,
            "issues": issues,
            "app_links": {
                "camera": f"/projects/{pid}/cameras/{cid}",
                "edit_camera": f"/projects/{pid}/cameras/{cid}/edit",
            },
        }


def _scan_lerobot_calibration_cache(
    cache_root: Path,
    *,
    robot_type: str | None = None,
) -> list[dict[str, Any]]:
    """Read calibration JSON files from LeRobot's local cache directory if present."""
    if not cache_root.is_dir():
        return []
    matches: list[dict[str, Any]] = []
    for json_path in sorted(cache_root.rglob("*.json"))[:50]:
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.debug("Skipping unreadable calibration file {}: {}", json_path, exc)
            continue
        if not isinstance(data, dict) or not data:
            continue
        # LeRobot SO-101 calibration files map joint names -> {id, drive_mode, homing_offset, range_min, range_max}.
        first_val = next(iter(data.values()))
        if not isinstance(first_val, dict) or "homing_offset" not in first_val:
            continue
        inferred_type = json_path.parent.name
        if robot_type and robot_type.lower() not in inferred_type.lower():
            continue
        matches.append(
            {
                "source": "lerobot_cache",
                "file_path": str(json_path),
                "robot_name": json_path.stem,
                "robot_type": inferred_type,
                "serial_number": None,
                "calibration": data,
            }
        )
    return matches


def _register_calibration_lookup_tool(mcp: MCPServer) -> None:
    @mcp.tool()
    async def find_robot_calibrations(
        serial_number: str | None = None,
        robot_type: str | None = None,
    ) -> dict[str, Any]:
        """Search existing Studio projects and LeRobot's local cache for saved robot calibrations (e.g. SO-101).

        Always match SO-101 calibrations by `serial_number` (not by `/dev/ttyACM*` port) because USB port numbers
        can swap across reboots or replugs.
        """
        robot_registry = get_robot_catalog_registry()
        studio_matches: list[dict[str, Any]] = []
        async with get_async_db_session_ctx() as db:
            projects = await ProjectService(db).get_project_list()
            robot_service = RobotService(db, robot_registry)
            for project in projects:
                robots = await robot_service.get_robot_list(project.id)
                for robot in robots:
                    if isinstance(robot, UnavailableRobot):
                        continue
                    if robot_type and robot.type.lower() != robot_type.lower():
                        continue
                    payload = robot.payload.model_dump(mode="json") if hasattr(robot.payload, "model_dump") else {}
                    calibration = payload.get("calibration")
                    if not calibration:
                        continue
                    robot_serial = payload.get("serial_number")
                    if serial_number and robot_serial != serial_number:
                        continue
                    studio_matches.append(
                        {
                            "source": "studio_project",
                            "project_id": str(project.id),
                            "project_name": project.name,
                            "robot_id": str(robot.id),
                            "robot_name": robot.name,
                            "robot_type": robot.type,
                            "serial_number": robot_serial,
                            "connection_string": payload.get("connection_string"),
                            "calibration": calibration,
                        }
                    )

        lerobot_cache_dir = Path.home() / ".cache" / "huggingface" / "lerobot" / "calibration"
        cache_matches = (
            _scan_lerobot_calibration_cache(lerobot_cache_dir, robot_type=robot_type)
            if serial_number is None
            else []
        )

        ctx = _current_ctx.get()
        setup_wizard = f"/projects/{ctx.project_id}/robots/new/so101-setup" if ctx and ctx.project_id else None
        return {
            "matches": [*studio_matches, *cache_matches],
            "note": (
                "Match SO-101 calibrations by serial_number, not /dev/ttyACM* port. "
                "If no calibration exists, direct the user to the SO-101 Setup Wizard."
            ),
            "app_links": {"so101_setup": setup_wizard} if setup_wizard else {},
        }


def _register_usb_doctor_tool(mcp: MCPServer) -> None:
    @mcp.tool()
    async def diagnose_usb_connections(selector: str | None = None, tree: bool = False) -> dict[str, Any]:
        """Run `physicalai doctor` USB topology and congestion diagnostics (Linux only, passive inspection).

        Args:
            selector: Optional USB device ID, endpoint path (e.g. '/dev/video0' or '/dev/ttyACM0'), or unique alias.
            tree: Include the USB hub topology tree in the rendered text output.
        """
        import asyncio

        from physicalai.diagnostics import diagnose, render

        try:
            report = await asyncio.to_thread(diagnose, selector)
        except NotImplementedError as exc:
            return {"supported": False, "error": str(exc)}
        except ValueError as exc:
            return {"supported": True, "error": str(exc)}

        return {
            "supported": True,
            "rendered": render.render_report(report, tree=tree, ansi=False),
            "report": report.to_dict(),
        }


def _register_setup_tools(mcp: MCPServer, *, on_invalidate: InvalidateCallback | None) -> None:
    def _notify_invalidate(resources: list[str]) -> None:
        if on_invalidate is not None:
            ctx = _current_ctx.get()
            if ctx is not None:
                on_invalidate(ctx.session_id, resources)

    @mcp.tool()
    async def create_project(name: str) -> dict[str, Any]:
        """Create a new Physical AI Studio project."""
        try:
            _require_ctx()
            project = Project(id=uuid4(), name=name)
            async with get_async_db_session_ctx() as db:
                created = await ProjectService(db).create_project(project)
        except Exception as exc:
            return _tool_error(exc)
        _notify_invalidate(["projects"])
        return {
            **created.model_dump(mode="json"),
            "app_links": {"project": f"/projects/{created.id}", "robots": f"/projects/{created.id}/robots"},
        }

    @mcp.tool()
    async def create_robot(
        name: str,
        robot_type: str,
        payload: dict[str, Any],
        project_id: str | None = None,
    ) -> dict[str, Any]:
        """Create a new robot in the active project (or explicit `project_id`). Check list_robot_catalog first."""
        try:
            pid = _require_project_id(project_id)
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
                created = await RobotService(db, robot_registry).create_robot(pid, robot)
        except Exception as exc:
            return _tool_error(exc)
        _notify_invalidate(["robots"])
        return {
            **created.model_dump(mode="json"),
            "project_id": str(pid),
            "app_links": {
                "open": f"/projects/{pid}/robots/{created.id}",
                "edit": f"/projects/{pid}/robots/{created.id}/edit",
            },
        }

    @mcp.tool()
    async def create_camera(
        name: str,
        driver: str,
        payload: dict[str, Any],
        fingerprint: dict[str, Any] | None = None,
        hardware_name: str | None = None,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        """Create a new camera in the active project (or explicit `project_id`). Check list_camera_catalog first."""
        try:
            pid = _require_project_id(project_id)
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
                created = await ProjectCameraService(db, robot_registry).create_camera(pid, camera)
        except Exception as exc:
            return _tool_error(exc)
        _notify_invalidate(["cameras"])
        return {
            **created.model_dump(mode="json"),
            "project_id": str(pid),
            "app_links": {
                "open": f"/projects/{pid}/cameras/{created.id}",
                "edit": f"/projects/{pid}/cameras/{created.id}/edit",
            },
        }

    @mcp.tool()
    async def create_environment(
        name: str,
        robots: list[dict[str, Any]],
        cameras: list[dict[str, Any]] | None = None,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        """Create a new environment linking robots and cameras in the active project (or explicit `project_id`).

        Each item in `robots` MUST have shape:
          {"robot_id": "<follower_uuid>", "tele_operator": {"type": "robot", "robot_id": "<leader_uuid>"}}
        or {"robot_id": "<uuid>", "tele_operator": {"type": "none"}}
        or {"robot_id": "<simulated_follower_uuid>", "tele_operator": {"type": "autopilot"}}.
        Each item in `cameras` MUST have shape: {"camera_id": "<camera_uuid>"}.
        """
        try:
            pid = _require_project_id(project_id)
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
                created = await EnvironmentService(db, robot_registry).create_environment(pid, environment)
        except Exception as exc:
            return _tool_error(exc, expected_schema=Environment.model_json_schema())
        _notify_invalidate(["environments"])
        return {
            **created.model_dump(mode="json"),
            "project_id": str(pid),
            "app_links": {
                "open": f"/projects/{pid}/environments/{created.id}",
                "edit": f"/projects/{pid}/environments/{created.id}/edit",
            },
        }


def _register_update_tools(mcp: MCPServer, *, on_invalidate: InvalidateCallback | None) -> None:
    def _notify_invalidate(resources: list[str]) -> None:
        if on_invalidate is not None:
            ctx = _current_ctx.get()
            if ctx is not None:
                on_invalidate(ctx.session_id, resources)

    @mcp.tool()
    async def update_robot(
        robot_id: str,
        name: str | None = None,
        payload: dict[str, Any] | None = None,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        """Update an existing robot's name and/or payload configuration in the active project."""
        try:
            pid = _require_project_id(project_id)
            rid = UUID(robot_id)
            robot_registry = get_robot_catalog_registry()
            async with get_async_db_session_ctx() as db:
                service = RobotService(db, robot_registry)
                existing = await service.get_robot_by_id(pid, rid)
                if isinstance(existing, UnavailableRobot):
                    raise ValueError(f"Cannot update robot '{existing.name}' because its plugin is unavailable.")
                current_data = existing.model_dump()
                merged_payload = {**current_data.get("payload", {}), **(payload or {})}
                updated_robot = RobotAdapter.validate_python(
                    {
                        "id": rid,
                        "name": name if name is not None else existing.name,
                        "type": existing.type,
                        "payload": merged_payload,
                    }
                )
                saved = await service.update_robot(pid, updated_robot)
        except Exception as exc:
            return _tool_error(exc)
        _notify_invalidate(["robots"])
        return {
            **saved.model_dump(mode="json"),
            "project_id": str(pid),
            "app_links": {
                "open": f"/projects/{pid}/robots/{saved.id}",
                "edit": f"/projects/{pid}/robots/{saved.id}/edit",
            },
        }

    @mcp.tool()
    async def update_camera(
        camera_id: str,
        name: str | None = None,
        payload: dict[str, Any] | None = None,
        fingerprint: dict[str, Any] | None = None,
        hardware_name: str | None = None,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        """Update an existing camera's configuration, name, or fingerprint in the active project."""
        try:
            pid = _require_project_id(project_id)
            cid = UUID(camera_id)
            robot_registry = get_robot_catalog_registry()
            async with get_async_db_session_ctx() as db:
                service = ProjectCameraService(db, robot_registry)
                existing = await service.get_camera_by_id(pid, cid)
                current_data = existing.model_dump()
                merged_payload = {**current_data.get("payload", {}), **(payload or {})}
                updated_camera = CameraAdapter.validate_python(
                    {
                        "id": cid,
                        "name": name if name is not None else existing.name,
                        "driver": existing.driver,
                        "fingerprint": fingerprint if fingerprint is not None else existing.fingerprint,
                        "hardware_name": hardware_name if hardware_name is not None else existing.hardware_name,
                        "payload": merged_payload,
                    }
                )
                saved = await service.update_camera(pid, updated_camera)
        except Exception as exc:
            return _tool_error(exc)
        _notify_invalidate(["cameras"])
        return {
            **saved.model_dump(mode="json"),
            "project_id": str(pid),
            "app_links": {
                "open": f"/projects/{pid}/cameras/{saved.id}",
                "edit": f"/projects/{pid}/cameras/{saved.id}/edit",
            },
        }


def _register_update_environment_tool(mcp: MCPServer, *, on_invalidate: InvalidateCallback | None) -> None:
    @mcp.tool()
    async def update_environment(
        environment_id: str,
        name: str | None = None,
        robots: list[dict[str, Any]] | None = None,
        cameras: list[dict[str, Any]] | None = None,
        project_id: str | None = None,
    ) -> dict[str, Any]:
        """Update an existing environment's name, robots, or cameras in the active project."""
        try:
            pid = _require_project_id(project_id)
            eid = UUID(environment_id)
            robot_registry = get_robot_catalog_registry()
            async with get_async_db_session_ctx() as db:
                service = EnvironmentService(db, robot_registry)
                existing = await service.get_environment_by_id(pid, eid)
                existing_robots = [
                    {"robot_id": str(r.robot.id), "tele_operator": r.tele_operator.model_dump(mode="json")}
                    for r in existing.robots
                ]
                existing_cameras = [{"camera_id": str(c.id)} for c in existing.cameras]
                updated_env = Environment.model_validate(
                    {
                        "id": eid,
                        "name": name if name is not None else existing.name,
                        "robots": robots if robots is not None else existing_robots,
                        "cameras": cameras if cameras is not None else existing_cameras,
                    }
                )
                saved = await service.update_environment(pid, updated_env)
        except Exception as exc:
            return _tool_error(exc, expected_schema=Environment.model_json_schema())
        if on_invalidate is not None:
            ctx = _current_ctx.get()
            if ctx is not None:
                on_invalidate(ctx.session_id, ["environments"])
        return {
            **saved.model_dump(mode="json"),
            "project_id": str(pid),
            "app_links": {
                "open": f"/projects/{pid}/environments/{saved.id}",
                "edit": f"/projects/{pid}/environments/{saved.id}/edit",
            },
        }


def create_studio_mcp_server(
    *,
    camera_claim_registry: CameraClaimRegistry | None = None,
    runtime_session_registry: RuntimeSessionRegistry | None = None,
    simulation_manager: SimulationManager | None = None,
    get_openapi_spec_fn: Callable[[], dict[str, Any]] | None = None,
    on_invalidate: InvalidateCallback | None = None,
    settings: Settings | None = None,
) -> MCPServer:
    """Build the Physical AI Studio MCP server with project setup and diagnostic tools."""
    resolved_settings = settings or get_settings()
    mcp = MCPServer(
        name="physicalai-studio",
        instructions=(
            "Tools for inspecting, diagnosing, and configuring the active Physical AI Studio project "
            "(robots, cameras, environments, local hardware, datasets, models, OpenAPI spec, and logs)."
        ),
    )

    def _notify_invalidate(resources: list[str]) -> None:
        if on_invalidate is not None:
            ctx = _current_ctx.get()
            if ctx is not None:
                on_invalidate(ctx.session_id, resources)

    _register_diagnostic_tools(mcp, camera_claim_registry=camera_claim_registry)
    _register_log_tools(mcp, settings=resolved_settings)
    _register_robot_diagnostic_tool(mcp, runtime_session_registry=runtime_session_registry)
    _register_camera_diagnostic_tool(mcp, camera_claim_registry=camera_claim_registry)
    _register_calibration_lookup_tool(mcp)
    _register_usb_doctor_tool(mcp)
    _register_setup_tools(mcp, on_invalidate=on_invalidate)
    _register_update_tools(mcp, on_invalidate=on_invalidate)
    _register_update_environment_tool(mcp, on_invalidate=on_invalidate)
    register_analysis_tools(
        mcp,
        require_ctx=_require_ctx,
        runtime_session_registry=runtime_session_registry,
        simulation_manager=simulation_manager,
    )
    register_docs_tools(mcp, require_ctx=_require_ctx)
    register_openapi_tools(
        mcp,
        get_openapi_spec_fn=get_openapi_spec_fn,
        api_base_url=f"http://127.0.0.1:{resolved_settings.port}",
        notify_invalidate=_notify_invalidate,
    )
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
