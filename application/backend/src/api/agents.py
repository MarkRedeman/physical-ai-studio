# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""REST and WebSocket endpoints for local ACP agent sessions."""

import asyncio
import contextlib
from typing import Any
from uuid import UUID

from fastapi import APIRouter, HTTPException, WebSocket, status
from fastapi.websockets import WebSocketDisconnect
from loguru import logger
from pydantic import BaseModel, Field

from api.dependencies import AcpSessionManagerDep, ProjectServiceDep, SettingsDep
from core.security.ssh_network_exposure import is_loopback_host
from schemas.agent import AgentInfo, AgentServerEvent, AgentSessionInfo, CreateAgentSessionRequest

router = APIRouter(tags=["Agents"])

_LOOPBACK_DISABLED_REASON = (
    "Local ACP agents are disabled when the backend is bound to a non-loopback address. "
    "Bind to 127.0.0.1 or ::1 to enable local agents."
)


class _ClientPromptMessage(BaseModel):
    type: str
    text: str | None = None
    request_id: str | None = None
    option_id: str | None = None
    context: dict[str, Any] = Field(default_factory=dict)


def _ensure_loopback(host: str) -> None:
    if not is_loopback_host(host):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=_LOOPBACK_DISABLED_REASON)


@router.get("/api/agents")
async def list_agents(manager: AcpSessionManagerDep, settings: SettingsDep) -> list[AgentInfo]:
    """List registered ACP-compatible agents and whether they are available locally."""
    enabled = is_loopback_host(settings.host)
    return manager.list_agents(
        enabled=enabled,
        disabled_reason=None if enabled else _LOOPBACK_DISABLED_REASON,
    )


@router.get("/api/projects/{project_id}/agents/sessions")
async def list_agent_sessions(
    project_id: UUID,
    manager: AcpSessionManagerDep,
    project_service: ProjectServiceDep,
    settings: SettingsDep,
) -> list[AgentSessionInfo]:
    """List active ACP agent sessions for a project."""
    _ensure_loopback(settings.host)
    await project_service.get_project_by_id(project_id)
    return manager.list_sessions(project_id)


@router.post("/api/projects/{project_id}/agents/sessions", status_code=status.HTTP_201_CREATED)
async def create_agent_session(
    project_id: UUID,
    request: CreateAgentSessionRequest,
    manager: AcpSessionManagerDep,
    project_service: ProjectServiceDep,
    settings: SettingsDep,
) -> AgentSessionInfo:
    """Spawn a local ACP agent subprocess and initialize a new project-scoped session."""
    _ensure_loopback(settings.host)
    await project_service.get_project_by_id(project_id)
    try:
        session = await manager.create_session(project_id=project_id, agent_id=request.agent_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to start ACP agent session")
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"Failed to start agent: {exc}") from exc
    return session.to_info()


@router.delete("/api/projects/{project_id}/agents/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def close_agent_session(
    project_id: UUID,
    session_id: str,
    manager: AcpSessionManagerDep,
    settings: SettingsDep,
) -> None:
    """Close an active ACP agent session and terminate its subprocess."""
    _ensure_loopback(settings.host)
    closed = await manager.close_session(project_id, session_id)
    if not closed:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Agent session not found")


@router.get(
    "/api/projects/{project_id}/agents/sessions/{session_id}/ws",
    tags=["WebSocket"],
    summary="ACP agent session stream (WebSocket)",
    status_code=426,
    responses={200: {"model": AgentServerEvent, "description": "JSON events pushed by the agent session"}},
)
async def agent_session_ws_doc(project_id: UUID, session_id: str) -> None:
    """This endpoint requires a WebSocket connection."""
    _ = (project_id, session_id)
    raise HTTPException(status_code=426, detail="Upgrade Required")


@router.websocket("/api/projects/{project_id}/agents/sessions/{session_id}/ws")
async def agent_session_websocket(
    websocket: WebSocket,
    project_id: UUID,
    session_id: str,
    manager: AcpSessionManagerDep,
    settings: SettingsDep,
) -> None:
    """Bidirectional WebSocket bridge for an active ACP agent session."""
    if not is_loopback_host(settings.host):
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason=_LOOPBACK_DISABLED_REASON)
        return

    session = manager.get_session(project_id, session_id)
    if session is None:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Agent session not found")
        return

    await websocket.accept()
    queue = session.subscribe()

    await websocket.send_json(
        AgentServerEvent(type="session_ready", data=session.to_info().model_dump(mode="json")).model_dump(mode="json")
    )

    async def _send_events() -> None:
        while True:
            event = await queue.get()
            await websocket.send_json(event.model_dump(mode="json"))

    async def _receive_commands() -> None:
        while True:
            raw = await websocket.receive_json()
            msg = _ClientPromptMessage.model_validate(raw)
            if msg.type == "prompt" and msg.text:
                prompt_text = msg.text
                if msg.context:
                    context_lines = ", ".join(f"{k}={v}" for k, v in msg.context.items() if v is not None)
                    if context_lines:
                        prompt_text = f"[Studio UI Context: {context_lines}]\n\n{prompt_text}"
                await manager.send_prompt(session, prompt_text)
            elif msg.type == "cancel":
                await manager.cancel_turn(session)
            elif msg.type == "permission_response" and msg.request_id:
                session.resolve_permission(msg.request_id, msg.option_id)

    sender = asyncio.create_task(_send_events())
    try:
        await _receive_commands()
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.warning("Agent WebSocket error for session {}: {}", session_id, exc)
    finally:
        sender.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await sender
        session.unsubscribe(queue)
