# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""REST and WebSocket endpoints for local ACP agent sessions (global and project-scoped)."""

import asyncio
import contextlib
from typing import Any
from uuid import UUID

from fastapi import APIRouter, HTTPException, WebSocket, status
from fastapi.websockets import WebSocketDisconnect
from loguru import logger
from pydantic import BaseModel, Field

from agents.mcp_tools_docs import read_documentation_file
from api.dependencies import AcpSessionManagerDep, ProjectServiceDep, SettingsDep
from core.security.ssh_network_exposure import is_loopback_host
from schemas.agent import (
    AgentDocContentResponse,
    AgentInfo,
    AgentServerEvent,
    AgentSessionInfo,
    CreateAgentSessionRequest,
    PreviousAgentSessionInfo,
)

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
    config_id: str | None = None
    value: str | None = None
    project_id: UUID | None = None
    page: str | None = None
    context: dict[str, Any] = Field(default_factory=dict)


def _ensure_loopback(host: str) -> None:
    if not is_loopback_host(host):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=_LOOPBACK_DISABLED_REASON)


async def _create_session_impl(
    manager: AcpSessionManagerDep,
    project_id: UUID | None,
    request: CreateAgentSessionRequest,
) -> AgentSessionInfo:
    try:
        session = await manager.create_session(
            project_id=project_id,
            agent_id=request.agent_id,
            resume_session_id=request.resume_session_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to start ACP agent session")
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"Failed to start agent: {exc}") from exc
    return session.to_info()


async def _list_previous_impl(
    manager: AcpSessionManagerDep,
    project_id: UUID | None,
    agent_id: str,
) -> list[PreviousAgentSessionInfo]:
    try:
        return await manager.list_previous_sessions(project_id=project_id, agent_id=agent_id)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        logger.warning("Failed to list previous sessions for agent {}: {}", agent_id, exc)
        return []


async def _delete_previous_impl(
    manager: AcpSessionManagerDep,
    project_id: UUID | None,
    acp_session_id: str,
    agent_id: str,
) -> None:
    try:
        await manager.delete_previous_session(
            project_id=project_id,
            acp_session_id=acp_session_id,
            agent_id=agent_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except Exception as exc:
        logger.warning("Failed to delete previous session {} for agent {}: {}", acp_session_id, agent_id, exc)
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"Failed to delete session: {exc}") from exc


async def _handle_client_message(
    msg: _ClientPromptMessage,
    session: Any,
    manager: AcpSessionManagerDep,
) -> None:
    if msg.type == "prompt" and msg.text:
        prompt_text = msg.text
        if msg.context:
            context_lines = ", ".join(f"{k}={v}" for k, v in msg.context.items() if v is not None)
            if context_lines:
                prompt_text = f"[Studio UI Context: {context_lines}]\n\n{prompt_text}"
        await manager.send_prompt(session, prompt_text, display_text=msg.text)
    elif msg.type == "cancel":
        await manager.cancel_turn(session)
    elif msg.type == "permission_response" and msg.request_id:
        session.resolve_permission(msg.request_id, msg.option_id)
    elif msg.type == "set_context":
        manager.update_session_project(session, msg.project_id)
    elif msg.type == "set_config_option" and msg.config_id and msg.value is not None:
        try:
            await manager.set_config_option(session, msg.config_id, msg.value)
        except Exception as exc:
            logger.warning("Failed to set config option {}={}: {}", msg.config_id, msg.value, exc)
            session.publish(
                AgentServerEvent(
                    type="error",
                    data={"message": f"Failed to change {msg.config_id}: {exc}"},
                )
            )


async def _run_agent_ws(
    websocket: WebSocket,
    project_id: UUID | None,
    session_id: str,
    manager: AcpSessionManagerDep,
    settings: SettingsDep,
) -> None:
    if not is_loopback_host(settings.host):
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason=_LOOPBACK_DISABLED_REASON)
        return

    session = (
        manager.get_session_by_id(session_id)
        if project_id is None
        else manager.get_session(project_id, session_id)
    )
    if session is None:
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Agent session not found")
        return

    await websocket.accept()
    queue = session.subscribe()

    await websocket.send_json(
        AgentServerEvent(type="session_ready", data=session.to_info().model_dump(mode="json")).model_dump(mode="json")
    )
    for past_event in list(session.history):
        await websocket.send_json(past_event.model_dump(mode="json"))

    async def _send_events() -> None:
        while True:
            event = await queue.get()
            await websocket.send_json(event.model_dump(mode="json"))

    async def _receive_commands() -> None:
        while True:
            raw = await websocket.receive_json()
            await _handle_client_message(_ClientPromptMessage.model_validate(raw), session, manager)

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


@router.get("/api/agents")
async def list_agents(manager: AcpSessionManagerDep, settings: SettingsDep) -> list[AgentInfo]:
    """List registered ACP-compatible agents and whether they are available and enabled."""
    enabled = is_loopback_host(settings.host)
    return manager.list_agents(
        enabled=enabled,
        disabled_reason=None if enabled else _LOOPBACK_DISABLED_REASON,
        enabled_ids=set(settings.agents.enabled_agents),
    )


@router.get("/api/agents/docs")
async def get_agent_documentation(path: str, settings: SettingsDep) -> AgentDocContentResponse:
    """Return the local Markdown contents of a Physical AI Studio documentation file."""
    _ensure_loopback(settings.host)
    doc = read_documentation_file(path)
    if doc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Documentation file '{path}' not found")
    return AgentDocContentResponse(**doc)


# ---------------------------------------------------------------------------
# Global (workspace-level, outside any project) agent session routes
# ---------------------------------------------------------------------------


@router.get("/api/agents/sessions")
async def list_global_agent_sessions(
    manager: AcpSessionManagerDep,
    settings: SettingsDep,
) -> list[AgentSessionInfo]:
    """List active global ACP agent sessions (not scoped to a specific project)."""
    _ensure_loopback(settings.host)
    return manager.list_sessions(project_id=None)


@router.get("/api/agents/previous-sessions")
async def list_global_previous_agent_sessions(
    manager: AcpSessionManagerDep,
    settings: SettingsDep,
    agent_id: str = "opencode",
) -> list[PreviousAgentSessionInfo]:
    """List previous global ACP sessions persisted by the agent."""
    _ensure_loopback(settings.host)
    return await _list_previous_impl(manager, None, agent_id)


@router.delete("/api/agents/previous-sessions/{acp_session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_global_previous_agent_session(
    acp_session_id: str,
    manager: AcpSessionManagerDep,
    settings: SettingsDep,
    agent_id: str = "opencode",
) -> None:
    """Delete a previously saved global ACP session."""
    _ensure_loopback(settings.host)
    await _delete_previous_impl(manager, None, acp_session_id, agent_id)


@router.post("/api/agents/sessions", status_code=status.HTTP_201_CREATED)
async def create_global_agent_session(
    request: CreateAgentSessionRequest,
    manager: AcpSessionManagerDep,
    settings: SettingsDep,
) -> AgentSessionInfo:
    """Spawn a local ACP agent subprocess outside of a specific project."""
    _ensure_loopback(settings.host)
    return await _create_session_impl(manager, request.project_id, request)


@router.delete("/api/agents/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
async def close_global_agent_session(
    session_id: str,
    manager: AcpSessionManagerDep,
    settings: SettingsDep,
) -> None:
    """Close an active global ACP agent session."""
    _ensure_loopback(settings.host)
    closed = await manager.close_session(None, session_id)
    if not closed:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Agent session not found")


@router.get(
    "/api/agents/sessions/{session_id}/ws",
    tags=["WebSocket"],
    summary="Global ACP agent session stream (WebSocket)",
    status_code=426,
    responses={200: {"model": AgentServerEvent, "description": "JSON events pushed by the agent session"}},
)
async def global_agent_session_ws_doc(session_id: str) -> None:
    """This endpoint requires a WebSocket connection."""
    _ = session_id
    raise HTTPException(status_code=426, detail="Upgrade Required")


@router.websocket("/api/agents/sessions/{session_id}/ws")
async def global_agent_session_websocket(
    websocket: WebSocket,
    session_id: str,
    manager: AcpSessionManagerDep,
    settings: SettingsDep,
) -> None:
    """Bidirectional WebSocket bridge for an active global ACP agent session."""
    await _run_agent_ws(websocket, None, session_id, manager, settings)


# ---------------------------------------------------------------------------
# Project-scoped agent session routes
# ---------------------------------------------------------------------------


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


@router.get("/api/projects/{project_id}/agents/previous-sessions")
async def list_previous_agent_sessions(
    project_id: UUID,
    manager: AcpSessionManagerDep,
    project_service: ProjectServiceDep,
    settings: SettingsDep,
    agent_id: str = "opencode",
) -> list[PreviousAgentSessionInfo]:
    """List previous ACP sessions persisted by the agent for this project workspace."""
    _ensure_loopback(settings.host)
    await project_service.get_project_by_id(project_id)
    return await _list_previous_impl(manager, project_id, agent_id)


@router.delete(
    "/api/projects/{project_id}/agents/previous-sessions/{acp_session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_previous_agent_session(
    project_id: UUID,
    acp_session_id: str,
    manager: AcpSessionManagerDep,
    project_service: ProjectServiceDep,
    settings: SettingsDep,
    agent_id: str = "opencode",
) -> None:
    """Delete a previously saved ACP session persisted by the agent."""
    _ensure_loopback(settings.host)
    await project_service.get_project_by_id(project_id)
    await _delete_previous_impl(manager, project_id, acp_session_id, agent_id)


@router.post("/api/projects/{project_id}/agents/sessions", status_code=status.HTTP_201_CREATED)
async def create_agent_session(
    project_id: UUID,
    request: CreateAgentSessionRequest,
    manager: AcpSessionManagerDep,
    project_service: ProjectServiceDep,
    settings: SettingsDep,
) -> AgentSessionInfo:
    """Spawn a local ACP agent subprocess and initialize or resume a project-scoped session."""
    _ensure_loopback(settings.host)
    await project_service.get_project_by_id(project_id)
    return await _create_session_impl(manager, project_id, request)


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
    await _run_agent_ws(websocket, project_id, session_id, manager, settings)
