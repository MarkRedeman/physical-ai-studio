# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Lifecycle manager for local ACP agent subprocesses and sessions."""

from __future__ import annotations

import asyncio
import contextlib
import secrets
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID, uuid4

if TYPE_CHECKING:
    from pathlib import Path

import acp
from acp.schema import (
    AgentMessageChunk,
    AgentThoughtChunk,
    AllowedOutcome,
    ContentToolCallContent,
    DeniedOutcome,
    FileEditToolCallContent,
    HttpHeader,
    HttpMcpServer,
    Implementation,
    PermissionOption,
    RequestPermissionResponse,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
)
from loguru import logger

from agents.mcp_server import StudioMcpContext
from agents.registry import AgentDefinition, AgentRegistry
from schemas.agent import AgentInfo, AgentServerEvent, AgentSessionInfo, AgentSessionStatus
from settings import Settings, get_settings

_WORKSPACE_AGENTS_MD = """# Physical AI Studio Project Workspace

You are connected to Physical AI Studio via the `physicalai-studio` MCP server.

## Available Capabilities
- Inspect the active project (`get_project_overview`, `list_robot_catalog`, `list_camera_catalog`).
- Diagnose local hardware and connection issues (`discover_cameras`, `discover_serial_ports`, `get_recent_logs`).
- Configure robots, cameras, and environments (`create_robot`, `create_camera`, `create_environment`).

## Guidelines
- Always inspect existing project state and hardware before proposing or creating new entities.
- Never attempt to actuate physical robot hardware directly; guide the user to Studio's calibration/teleop UI.
- Keep responses concise and actionable.
"""


def _extract_text(content: Any) -> str:
    if isinstance(content, TextContentBlock):
        return content.text
    if hasattr(content, "text") and isinstance(content.text, str):
        return content.text
    return ""


def _serialize_tool_content(content: list[Any] | None) -> list[dict[str, Any]]:
    if not content:
        return []
    serialized: list[dict[str, Any]] = []
    for item in content:
        if isinstance(item, FileEditToolCallContent):
            serialized.append(
                {
                    "type": "diff",
                    "path": item.path,
                    "old_text": item.old_text,
                    "new_text": item.new_text,
                }
            )
        elif isinstance(item, ContentToolCallContent):
            text = _extract_text(item.content)
            if text:
                serialized.append({"type": "text", "text": text})
    return serialized


class _StudioAcpClient:
    """ACP Client callbacks forwarding notifications and permission requests to a ManagedAgentSession."""

    def __init__(self) -> None:
        self.session: ManagedAgentSession | None = None

    def on_connect(self, conn: Any) -> None:
        _ = conn

    async def session_update(self, session_id: str, update: Any, **_kwargs: Any) -> None:
        _ = session_id
        session = self.session
        if session is None:
            return
        if isinstance(update, AgentMessageChunk):
            text = _extract_text(update.content)
            if text:
                session.publish(AgentServerEvent(type="agent_message_chunk", data={"text": text}))
        elif isinstance(update, AgentThoughtChunk):
            text = _extract_text(update.content)
            if text:
                session.publish(AgentServerEvent(type="agent_thought_chunk", data={"text": text}))
        elif isinstance(update, ToolCallStart):
            session.publish(
                AgentServerEvent(
                    type="tool_call_start",
                    data={
                        "tool_call_id": update.tool_call_id,
                        "title": update.title,
                        "name": update.name,
                        "kind": update.kind,
                        "status": update.status,
                        "raw_input": update.raw_input,
                        "raw_output": update.raw_output,
                        "content": _serialize_tool_content(update.content),
                    },
                )
            )
        elif isinstance(update, ToolCallProgress):
            session.publish(
                AgentServerEvent(
                    type="tool_call_progress",
                    data={
                        "tool_call_id": update.tool_call_id,
                        "title": update.title,
                        "name": update.name,
                        "kind": update.kind,
                        "status": update.status,
                        "raw_input": update.raw_input,
                        "raw_output": update.raw_output,
                        "content": _serialize_tool_content(update.content),
                    },
                )
            )

    async def request_permission(
        self,
        session_id: str,
        tool_call: ToolCallUpdate,
        options: list[PermissionOption],
        **_kwargs: Any,
    ) -> RequestPermissionResponse:
        _ = session_id
        session = self.session
        if session is None:
            return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))

        request_id = str(uuid4())
        loop = asyncio.get_running_loop()
        future: asyncio.Future[RequestPermissionResponse] = loop.create_future()
        session.pending_permissions[request_id] = future

        session.publish(
            AgentServerEvent(
                type="permission_request",
                data={
                    "request_id": request_id,
                    "tool_call_id": tool_call.tool_call_id,
                    "title": tool_call.title or tool_call.name or "Tool approval requested",
                    "kind": tool_call.kind,
                    "raw_input": tool_call.raw_input,
                    "options": [
                        {"option_id": opt.option_id, "name": opt.name, "kind": opt.kind}
                        for opt in options
                    ],
                },
            )
        )

        try:
            return await future
        finally:
            session.pending_permissions.pop(request_id, None)


@dataclass
class ManagedAgentSession:
    """In-memory state for a running ACP agent subprocess and session."""

    id: str
    project_id: UUID
    definition: AgentDefinition
    agent_name: str
    acp_session_id: str
    cwd: Path
    mcp_token: str
    conn: Any
    exit_stack: AsyncExitStack
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    status: AgentSessionStatus = "ready"
    subscribers: set[asyncio.Queue[AgentServerEvent]] = field(default_factory=set)
    pending_permissions: dict[str, asyncio.Future[RequestPermissionResponse]] = field(default_factory=dict)
    active_prompt_task: asyncio.Task[None] | None = None

    def to_info(self) -> AgentSessionInfo:
        return AgentSessionInfo(
            id=self.id,
            project_id=self.project_id,
            agent_id=self.definition.id,
            agent_name=self.agent_name,
            acp_session_id=self.acp_session_id,
            cwd=str(self.cwd),
            status=self.status,
            created_at=self.created_at,
        )

    def subscribe(self) -> asyncio.Queue[AgentServerEvent]:
        queue: asyncio.Queue[AgentServerEvent] = asyncio.Queue()
        self.subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[AgentServerEvent]) -> None:
        self.subscribers.discard(queue)

    def publish(self, event: AgentServerEvent) -> None:
        for queue in list(self.subscribers):
            queue.put_nowait(event)

    def resolve_permission(self, request_id: str, option_id: str | None) -> bool:
        future = self.pending_permissions.get(request_id)
        if future is None or future.done():
            return False
        if option_id is None:
            future.set_result(RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled")))
        else:
            future.set_result(
                RequestPermissionResponse(outcome=AllowedOutcome(outcome="selected", option_id=option_id))
            )
        return True

    def cancel_pending_permissions(self) -> None:
        for future in list(self.pending_permissions.values()):
            if not future.done():
                future.set_result(RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled")))
        self.pending_permissions.clear()


class AcpSessionManager:
    """Spawns and supervises local ACP agent sessions."""

    def __init__(
        self,
        *,
        registry: AgentRegistry | None = None,
        settings: Settings | None = None,
        mcp_base_url: str | None = None,
    ) -> None:
        self._registry = registry or AgentRegistry()
        self._settings = settings or get_settings()
        self._mcp_base_url = mcp_base_url
        self._sessions: dict[str, ManagedAgentSession] = {}
        self._tokens: dict[str, StudioMcpContext] = {}

    @property
    def registry(self) -> AgentRegistry:
        return self._registry

    def list_agents(self, *, enabled: bool = True, disabled_reason: str | None = None) -> list[AgentInfo]:
        return self._registry.list_agents(enabled=enabled, disabled_reason=disabled_reason)

    def list_sessions(self, project_id: UUID) -> list[AgentSessionInfo]:
        return [s.to_info() for s in self._sessions.values() if s.project_id == project_id]

    def get_session(self, project_id: UUID, session_id: str) -> ManagedAgentSession | None:
        session = self._sessions.get(session_id)
        if session is None or session.project_id != project_id:
            return None
        return session

    def resolve_mcp_token(self, token: str) -> StudioMcpContext | None:
        return self._tokens.get(token)

    def notify_invalidate(self, session_id: str, resources: list[str]) -> None:
        session = self._sessions.get(session_id)
        if session is not None:
            session.publish(AgentServerEvent(type="studio_invalidate", data={"resources": resources}))

    def _prepare_workspace(self, project_id: UUID) -> Path:
        workspace = self._settings.storage_dir / "projects" / str(project_id) / "workspace"
        workspace.mkdir(parents=True, exist_ok=True)
        agents_md = workspace / "AGENTS.md"
        if not agents_md.exists():
            agents_md.write_text(_WORKSPACE_AGENTS_MD, encoding="utf-8")
        return workspace

    def _resolve_mcp_url(self) -> str:
        if self._mcp_base_url is not None:
            return self._mcp_base_url
        return f"http://127.0.0.1:{self._settings.port}/api/mcp/"

    async def create_session(self, project_id: UUID, agent_id: str = "opencode") -> ManagedAgentSession:
        definition = self._registry.get(agent_id)
        if definition is None:
            raise ValueError(f"Unknown agent '{agent_id}'.")

        binary_path = self._registry.resolve_binary(definition)
        if binary_path is None:
            raise FileNotFoundError(f"Agent executable '{definition.binary}' was not found on PATH.")

        workspace = self._prepare_workspace(project_id)
        session_id = str(uuid4())
        mcp_token = secrets.token_urlsafe(32)
        self._tokens[mcp_token] = StudioMcpContext(project_id=project_id, session_id=session_id)

        exit_stack = AsyncExitStack()
        placeholder: ManagedAgentSession | None = None

        try:
            acp_client = _StudioAcpClient()
            conn, _proc = await exit_stack.enter_async_context(
                acp.spawn_agent_process(
                    acp_client,  # type: ignore[arg-type]
                    binary_path,
                    *definition.args,
                    cwd=str(workspace),
                )
            )

            init_resp = await conn.initialize(
                protocol_version=acp.PROTOCOL_VERSION,
                client_info=Implementation(name="physicalai-studio", version=self._settings.version),
            )

            mcp_servers: list[Any] = []
            agent_caps = init_resp.agent_capabilities
            if agent_caps and agent_caps.mcp_capabilities and agent_caps.mcp_capabilities.http:
                mcp_servers.append(
                    HttpMcpServer(
                        type="http",
                        name="physicalai-studio",
                        url=self._resolve_mcp_url(),
                        headers=[HttpHeader(name="Authorization", value=f"Bearer {mcp_token}")],
                    )
                )
            else:
                logger.warning(
                    "Agent '{}' does not advertise mcp_capabilities.http; starting without Studio MCP tools.",
                    definition.id,
                )

            new_sess_resp = await conn.new_session(cwd=str(workspace), mcp_servers=mcp_servers)
            agent_name = (
                init_resp.agent_info.name
                if init_resp.agent_info and init_resp.agent_info.name
                else definition.name
            )

            placeholder = ManagedAgentSession(
                id=session_id,
                project_id=project_id,
                definition=definition,
                agent_name=agent_name,
                acp_session_id=new_sess_resp.session_id,
                cwd=workspace,
                mcp_token=mcp_token,
                conn=conn,
                exit_stack=exit_stack,
            )
            acp_client.session = placeholder
            self._sessions[session_id] = placeholder
            logger.info(
                "Started ACP session {} ({}) for project {} in {}",
                session_id,
                agent_name,
                project_id,
                workspace,
            )
            return placeholder
        except Exception:
            self._tokens.pop(mcp_token, None)
            await exit_stack.aclose()
            raise

    async def send_prompt(self, session: ManagedAgentSession, text: str) -> None:
        """Start a prompt turn asynchronously on *session*."""
        if session.active_prompt_task is not None and not session.active_prompt_task.done():
            session.publish(AgentServerEvent(type="error", data={"message": "Agent is already processing a prompt."}))
            return

        async def _run_turn() -> None:
            session.status = "busy"
            try:
                response = await session.conn.prompt(
                    session_id=session.acp_session_id,
                    prompt=[TextContentBlock(type="text", text=text)],
                )
                stop_reason = getattr(response, "stop_reason", "end_turn")
                session.status = "ready"
                session.publish(AgentServerEvent(type="turn_complete", data={"stop_reason": stop_reason}))
            except asyncio.CancelledError:
                session.status = "ready"
                session.publish(AgentServerEvent(type="turn_complete", data={"stop_reason": "cancelled"}))
            except Exception as exc:
                logger.exception("ACP prompt turn failed for session {}", session.id)
                session.status = "ready"
                session.publish(AgentServerEvent(type="error", data={"message": str(exc)}))

        session.active_prompt_task = asyncio.create_task(_run_turn())

    async def cancel_turn(self, session: ManagedAgentSession) -> None:
        """Cancel an in-flight prompt turn on *session*."""
        session.cancel_pending_permissions()
        with contextlib.suppress(Exception):
            await session.conn.cancel(session_id=session.acp_session_id)
        if session.active_prompt_task is not None and not session.active_prompt_task.done():
            session.active_prompt_task.cancel()

    async def close_session(self, project_id: UUID, session_id: str) -> bool:
        session = self.get_session(project_id, session_id)
        if session is None:
            return False
        await self._teardown_session(session)
        return True

    async def _teardown_session(self, session: ManagedAgentSession) -> None:
        self._sessions.pop(session.id, None)
        self._tokens.pop(session.mcp_token, None)
        session.status = "closed"
        session.cancel_pending_permissions()
        if session.active_prompt_task is not None and not session.active_prompt_task.done():
            session.active_prompt_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await session.active_prompt_task
        with contextlib.suppress(Exception):
            await session.exit_stack.aclose()
        logger.info("Closed ACP session {}", session.id)

    async def shutdown(self) -> None:
        """Terminate all active ACP agent subprocesses."""
        for session in list(self._sessions.values()):
            await self._teardown_session(session)
