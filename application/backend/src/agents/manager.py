# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Lifecycle manager for local ACP agent subprocesses and sessions."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import secrets
import sys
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
    ConfigOptionUpdate,
    ContentToolCallContent,
    DeniedOutcome,
    EnvVariable,
    FileEditToolCallContent,
    HttpHeader,
    HttpMcpServer,
    Implementation,
    McpServerStdio,
    PermissionOption,
    RequestPermissionResponse,
    SystemPrompt,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
    UserMessageChunk,
)
from loguru import logger

from agents.mcp_server import StudioMcpContext
from agents.prompts import build_studio_system_prompt, build_workspace_agents_md
from agents.recorder import AgentSessionRecorder
from agents.registry import AgentDefinition, AgentRegistry
from schemas.agent import (
    AgentConfigOption,
    AgentConfigOptionChoice,
    AgentInfo,
    AgentServerEvent,
    AgentSessionInfo,
    AgentSessionStatus,
    PreviousAgentSessionInfo,
)
from settings import Settings, get_settings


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


def _normalize_config_options(raw_options: list[Any] | None) -> list[AgentConfigOption]:
    """Convert ACP SessionConfigOption entries (flat or grouped) into Studio's schema."""
    if not raw_options:
        return []
    result: list[AgentConfigOption] = []
    for raw in raw_options:
        item = raw.model_dump(exclude_none=True) if hasattr(raw, "model_dump") else raw
        if not isinstance(item, dict):
            continue
        opt_id = item.get("id")
        name = item.get("name")
        current_value = item.get("current_value")
        if not isinstance(opt_id, str) or not isinstance(name, str) or not isinstance(current_value, str):
            continue

        choices: list[AgentConfigOptionChoice] = []
        for entry in item.get("options", []):
            if not isinstance(entry, dict):
                continue
            if "options" in entry and isinstance(entry["options"], list):
                group_name = entry.get("name")
                for sub in entry["options"]:
                    if isinstance(sub, dict) and isinstance(sub.get("value"), str) and isinstance(sub.get("name"), str):
                        label = f"{group_name} / {sub['name']}" if isinstance(group_name, str) else sub["name"]
                        choices.append(
                            AgentConfigOptionChoice(
                                value=sub["value"],
                                name=label,
                                description=sub.get("description") if isinstance(sub.get("description"), str) else None,
                            )
                        )
            elif isinstance(entry.get("value"), str) and isinstance(entry.get("name"), str):
                choices.append(
                    AgentConfigOptionChoice(
                        value=entry["value"],
                        name=entry["name"],
                        description=entry.get("description") if isinstance(entry.get("description"), str) else None,
                    )
                )

        if choices:
            category = item.get("category")
            result.append(
                AgentConfigOption(
                    id=opt_id,
                    name=name,
                    category=category if isinstance(category, str) else None,
                    current_value=current_value,
                    options=choices,
                )
            )
    return result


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
        if isinstance(update, UserMessageChunk):
            text = _extract_text(update.content)
            if text:
                session.publish(AgentServerEvent(type="user_message_chunk", data={"text": text}))
        elif isinstance(update, AgentMessageChunk):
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
        elif isinstance(update, ConfigOptionUpdate):
            normalized = _normalize_config_options(update.config_options)
            session.config_options = normalized
            session.publish(
                AgentServerEvent(
                    type="config_options_update",
                    data={"config_options": [opt.model_dump(mode="json") for opt in normalized]},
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
    project_id: UUID | None
    definition: AgentDefinition
    agent_name: str
    acp_session_id: str
    cwd: Path
    mcp_token: str
    conn: Any
    exit_stack: AsyncExitStack
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    status: AgentSessionStatus = "ready"
    config_options: list[AgentConfigOption] = field(default_factory=list)
    history: list[AgentServerEvent] = field(default_factory=list)
    recorder: AgentSessionRecorder | None = None
    subscribers: set[asyncio.Queue[AgentServerEvent]] = field(default_factory=set)
    pending_permissions: dict[str, asyncio.Future[RequestPermissionResponse]] = field(default_factory=dict)
    active_prompt_task: asyncio.Task[None] | None = None

    _HISTORY_EVENT_TYPES = frozenset(
        {
            "user_message_chunk",
            "agent_message_chunk",
            "agent_thought_chunk",
            "tool_call_start",
            "tool_call_progress",
        }
    )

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
            config_options=self.config_options,
        )

    def subscribe(self) -> asyncio.Queue[AgentServerEvent]:
        queue: asyncio.Queue[AgentServerEvent] = asyncio.Queue()
        self.subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[AgentServerEvent]) -> None:
        self.subscribers.discard(queue)

    def publish(self, event: AgentServerEvent, *, record: bool = True) -> None:
        if record and event.type in self._HISTORY_EVENT_TYPES:
            self.history.append(event)
        if self.recorder is not None:
            self.recorder.record_event(event.type, event.data)
        for queue in list(self.subscribers):
            queue.put_nowait(event)

    def resolve_permission(self, request_id: str, option_id: str | None) -> bool:
        future = self.pending_permissions.get(request_id)
        if future is None or future.done():
            return False
        if self.recorder is not None:
            self.recorder.record_event(
                "permission_response",
                {"request_id": request_id, "option_id": option_id},
            )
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

    def list_agents(
        self,
        *,
        enabled: bool = True,
        disabled_reason: str | None = None,
        enabled_ids: set[str] | None = None,
    ) -> list[AgentInfo]:
        return self._registry.list_agents(
            enabled=enabled,
            disabled_reason=disabled_reason,
            enabled_ids=enabled_ids,
        )

    def list_sessions(self, project_id: UUID | None = None) -> list[AgentSessionInfo]:
        return [s.to_info() for s in self._sessions.values() if s.project_id == project_id]

    def get_session(self, project_id: UUID | None, session_id: str) -> ManagedAgentSession | None:
        session = self._sessions.get(session_id)
        if session is None:
            return None
        if project_id is not None and session.project_id != project_id:
            return None
        return session

    def get_session_by_id(self, session_id: str) -> ManagedAgentSession | None:
        return self._sessions.get(session_id)

    def update_session_project(self, session: ManagedAgentSession, project_id: UUID | None) -> None:
        """Update the active project scope for *session* and its MCP token on the fly."""
        session.project_id = project_id
        if session.mcp_token in self._tokens:
            self._tokens[session.mcp_token] = StudioMcpContext(project_id=project_id, session_id=session.id)
        if session.recorder is not None:
            session.recorder.record_event(
                "set_context",
                {"project_id": str(project_id) if project_id is not None else None},
            )
            session.recorder.write_meta(session.to_info().model_dump(mode="json"))

    def resolve_mcp_token(self, token: str) -> StudioMcpContext | None:
        return self._tokens.get(token)

    def notify_invalidate(self, session_id: str, resources: list[str]) -> None:
        session = self._sessions.get(session_id)
        if session is not None:
            session.publish(AgentServerEvent(type="studio_invalidate", data={"resources": resources}))

    def _prepare_workspace(self, project_id: UUID | None) -> Path:
        workspace = (
            self._settings.storage_dir / "projects" / str(project_id) / "workspace"
            if project_id is not None
            else self._settings.storage_dir / "workspace"
        )
        workspace.mkdir(parents=True, exist_ok=True)
        agents_md = workspace / "AGENTS.md"
        if not agents_md.exists() or agents_md.read_text(encoding="utf-8").startswith(
            ("# Physical AI Studio Project Workspace", "# Physical AI Studio Workspace")
        ):
            agents_md.write_text(build_workspace_agents_md(has_project=project_id is not None), encoding="utf-8")

        # Write project-local Pi MCP config referencing ${STUDIO_MCP_TOKEN} (never persists secrets).
        pi_dir = workspace / ".pi"
        pi_dir.mkdir(exist_ok=True)
        pi_mcp_path = pi_dir / "mcp.json"
        pi_mcp_config = {
            "mcpServers": {
                "physicalai-studio": {
                    "url": self._resolve_mcp_url(),
                    "headers": {"Authorization": "Bearer ${STUDIO_MCP_TOKEN}"},
                    "exposure": "direct",
                }
            }
        }
        pi_mcp_path.write_text(json.dumps(pi_mcp_config, indent=2) + "\n", encoding="utf-8")
        return workspace

    def _build_agent_env(self, definition: AgentDefinition, mcp_token: str, *, has_project: bool) -> dict[str, str]:
        env = {
            **os.environ,
            "STUDIO_MCP_URL": self._resolve_mcp_url(),
            "STUDIO_MCP_TOKEN": mcp_token,
            "STUDIO_MCP_CLI": f"{sys.executable} -m agents.mcp_cli",
            "STUDIO_HAS_PROJECT": "1" if has_project else "0",
        }
        if definition.id == "studio-assistant":
            assistant = get_settings().agents.assistant
            env["STUDIO_ASSISTANT_BASE_URL"] = assistant.base_url
            env["STUDIO_ASSISTANT_MODEL"] = assistant.model
            if assistant.api_key is not None:
                env["STUDIO_ASSISTANT_API_KEY"] = assistant.api_key.get_secret_value()
        return env

    def _resolve_mcp_url(self) -> str:
        if self._mcp_base_url is not None:
            return self._mcp_base_url
        return f"http://127.0.0.1:{self._settings.port}/api/mcp/"

    def _build_mcp_servers(self, agent_caps: Any, mcp_token: str) -> list[Any]:
        mcp_url = self._resolve_mcp_url()
        if agent_caps and agent_caps.mcp_capabilities and agent_caps.mcp_capabilities.http:
            return [
                HttpMcpServer(
                    type="http",
                    name="physicalai-studio",
                    url=mcp_url,
                    headers=[HttpHeader(name="Authorization", value=f"Bearer {mcp_token}")],
                )
            ]
        return [
            McpServerStdio(
                name="physicalai-studio",
                command=sys.executable,
                args=["-m", "agents.mcp_stdio_bridge", "--url", mcp_url],
                env=[EnvVariable(name="STUDIO_MCP_TOKEN", value=mcp_token)],
            )
        ]

    async def list_previous_sessions(
        self,
        project_id: UUID | None = None,
        agent_id: str = "opencode",
    ) -> list[PreviousAgentSessionInfo]:
        """Query the ACP agent for previous sessions in this project's workspace."""
        definition = self._registry.get(agent_id)
        if definition is None:
            raise ValueError(f"Unknown agent '{agent_id}'.")

        workspace = self._prepare_workspace(project_id)

        # Reuse an already-running session connection for this project & agent if available.
        for active in self._sessions.values():
            if active.project_id == project_id and active.definition.id == agent_id:
                try:
                    resp = await active.conn.list_sessions(cwd=str(workspace))
                    return self._format_previous_sessions(agent_id, resp.sessions)
                except Exception as exc:
                    logger.debug("Active session list_sessions failed: {}", exc)
                    return []

        launch = self._registry.resolve_launch(definition)
        if launch is None:
            return []
        binary_path, launch_args, _candidate = launch

        async with acp.spawn_agent_process(
            _StudioAcpClient(),  # type: ignore[arg-type]
            binary_path,
            *launch_args,
            cwd=str(workspace),
        ) as (conn, _proc):
            init_resp = await conn.initialize(
                protocol_version=acp.PROTOCOL_VERSION,
                client_info=Implementation(name="physicalai-studio", version=self._settings.version),
            )
            session_caps = init_resp.agent_capabilities.session_capabilities if init_resp.agent_capabilities else None
            if session_caps is None or getattr(session_caps, "list", None) is None:
                return []
            resp = await conn.list_sessions(cwd=str(workspace))
            return self._format_previous_sessions(agent_id, resp.sessions)

    async def delete_previous_session(
        self,
        project_id: UUID | None,
        acp_session_id: str,
        agent_id: str = "opencode",
    ) -> None:
        """Delete a previously saved ACP session via the agent's `session/delete` method."""
        definition = self._registry.get(agent_id)
        if definition is None:
            raise ValueError(f"Unknown agent '{agent_id}'.")

        workspace = self._prepare_workspace(project_id)

        # If an active Studio session is currently holding this ACP session, close it first.
        for active in list(self._sessions.values()):
            if active.project_id == project_id and active.acp_session_id == acp_session_id:
                await self._teardown_session(active)

        # Reuse another active connection for this project & agent if available.
        for active in self._sessions.values():
            if active.project_id == project_id and active.definition.id == agent_id:
                await active.conn.delete_session(session_id=acp_session_id)
                return

        launch = self._registry.resolve_launch(definition)
        if launch is None:
            raise FileNotFoundError(
                definition.install_hint or f"Agent executable '{definition.command_display}' was not found on PATH."
            )
        binary_path, launch_args, _candidate = launch

        async with acp.spawn_agent_process(
            _StudioAcpClient(),  # type: ignore[arg-type]
            binary_path,
            *launch_args,
            cwd=str(workspace),
        ) as (conn, _proc):
            init_resp = await conn.initialize(
                protocol_version=acp.PROTOCOL_VERSION,
                client_info=Implementation(name="physicalai-studio", version=self._settings.version),
            )
            session_caps = init_resp.agent_capabilities.session_capabilities if init_resp.agent_capabilities else None
            if session_caps is None or getattr(session_caps, "delete", None) is None:
                raise ValueError(f"Agent '{definition.id}' does not support deleting sessions.")
            await conn.delete_session(session_id=acp_session_id)

    @staticmethod
    def _format_previous_sessions(agent_id: str, sessions: list[Any]) -> list[PreviousAgentSessionInfo]:
        return [
            PreviousAgentSessionInfo(
                session_id=s.session_id,
                agent_id=agent_id,
                title=getattr(s, "title", None),
                updated_at=getattr(s, "updated_at", None),
                cwd=getattr(s, "cwd", None),
            )
            for s in sessions
        ]

    async def create_session(
        self,
        project_id: UUID | None = None,
        agent_id: str = "opencode",
        resume_session_id: str | None = None,
    ) -> ManagedAgentSession:
        definition = self._registry.get(agent_id)
        if definition is None:
            raise ValueError(f"Unknown agent '{agent_id}'.")

        launch = self._registry.resolve_launch(definition)
        if launch is None:
            raise FileNotFoundError(
                definition.install_hint or f"Agent executable '{definition.command_display}' was not found on PATH."
            )
        binary_path, launch_args, _candidate = launch

        workspace = self._prepare_workspace(project_id)
        session_id = str(uuid4())
        mcp_token = secrets.token_urlsafe(32)
        self._tokens[mcp_token] = StudioMcpContext(project_id=project_id, session_id=session_id)

        exit_stack = AsyncExitStack()

        try:
            acp_client = _StudioAcpClient()
            has_project = project_id is not None
            conn, _proc = await exit_stack.enter_async_context(
                acp.spawn_agent_process(
                    acp_client,  # type: ignore[arg-type]
                    binary_path,
                    *launch_args,
                    cwd=str(workspace),
                    env=self._build_agent_env(definition, mcp_token, has_project=has_project),
                )
            )

            init_resp = await conn.initialize(
                protocol_version=acp.PROTOCOL_VERSION,
                client_info=Implementation(name="physicalai-studio", version=self._settings.version),
            )

            agent_caps = init_resp.agent_capabilities
            mcp_servers = self._build_mcp_servers(agent_caps, mcp_token)
            session_caps = agent_caps.session_capabilities if agent_caps else None
            system_prompt: SystemPrompt | None = None
            if session_caps and getattr(session_caps, "system_prompt", None) is not None:
                system_prompt = SystemPrompt(
                    mode="append",
                    content=[TextContentBlock(type="text", text=build_studio_system_prompt(has_project=has_project))],
                )

            agent_name = (
                init_resp.agent_info.name
                if init_resp.agent_info and init_resp.agent_info.name
                else definition.name
            )

            recorder = AgentSessionRecorder(self._settings.storage_dir, session_id)
            placeholder = ManagedAgentSession(
                id=session_id,
                project_id=project_id,
                definition=definition,
                agent_name=agent_name,
                acp_session_id=resume_session_id or "",
                cwd=workspace,
                mcp_token=mcp_token,
                conn=conn,
                exit_stack=exit_stack,
                recorder=recorder,
            )
            # Attach before load_session so replayed session/update events are captured in history.
            acp_client.session = placeholder

            if resume_session_id:
                if agent_caps and agent_caps.load_session:
                    loaded = await conn.load_session(
                        cwd=str(workspace),
                        session_id=resume_session_id,
                        mcp_servers=mcp_servers,
                        system_prompt=system_prompt,
                    )
                    placeholder.acp_session_id = resume_session_id
                    placeholder.config_options = _normalize_config_options(getattr(loaded, "config_options", None))
                elif session_caps and getattr(session_caps, "resume", None) is not None:
                    resumed = await conn.resume_session(
                        session_id=resume_session_id,
                        cwd=str(workspace),
                        mcp_servers=mcp_servers,
                        system_prompt=system_prompt,
                    )
                    placeholder.acp_session_id = resume_session_id
                    placeholder.config_options = _normalize_config_options(getattr(resumed, "config_options", None))
                else:
                    raise ValueError(f"Agent '{definition.id}' does not support loading or resuming sessions.")
            else:
                new_sess_resp = await conn.new_session(
                    cwd=str(workspace),
                    mcp_servers=mcp_servers,
                    system_prompt=system_prompt,
                )
                placeholder.acp_session_id = new_sess_resp.session_id
                placeholder.config_options = _normalize_config_options(getattr(new_sess_resp, "config_options", None))

            self._sessions[session_id] = placeholder
            recorder.write_meta(placeholder.to_info().model_dump(mode="json"))
            logger.info(
                "Started ACP session {} ({}, acp_session_id={}) for project {} in {}",
                session_id,
                agent_name,
                placeholder.acp_session_id,
                project_id,
                workspace,
            )
            return placeholder
        except Exception:
            self._tokens.pop(mcp_token, None)
            await exit_stack.aclose()
            raise

    async def send_prompt(self, session: ManagedAgentSession, text: str, *, display_text: str | None = None) -> None:
        """Start a prompt turn asynchronously on *session*."""
        if session.active_prompt_task is not None and not session.active_prompt_task.done():
            session.publish(AgentServerEvent(type="error", data={"message": "Agent is already processing a prompt."}))
            return

        shown_text = display_text if display_text is not None else text
        session.history.append(AgentServerEvent(type="user_message_chunk", data={"text": shown_text}))
        if session.recorder is not None:
            session.recorder.record_event("user_prompt", {"text": shown_text, "full_text": text})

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
                detail = str(exc)
                if isinstance(exc, acp.RequestError) and exc.data:
                    detail = f"{exc}: {exc.data}"
                logger.exception("ACP prompt turn failed for session {}: {}", session.id, detail)
                session.status = "ready"
                session.publish(AgentServerEvent(type="error", data={"message": detail}))

        session.active_prompt_task = asyncio.create_task(_run_turn())

    async def set_config_option(
        self,
        session: ManagedAgentSession,
        config_id: str,
        value: str,
    ) -> list[AgentConfigOption]:
        """Update a session configuration option (such as model or mode) on the ACP agent."""
        response = await session.conn.set_config_option(
            config_id=config_id,
            session_id=session.acp_session_id,
            value=value,
        )
        updated = _normalize_config_options(getattr(response, "config_options", None))
        if updated:
            session.config_options = updated
        else:
            session.config_options = [
                opt.model_copy(update={"current_value": value}) if opt.id == config_id else opt
                for opt in session.config_options
            ]
        session.publish(
            AgentServerEvent(
                type="config_options_update",
                data={"config_options": [opt.model_dump(mode="json") for opt in session.config_options]},
            )
        )
        return session.config_options

    async def cancel_turn(self, session: ManagedAgentSession) -> None:
        """Cancel an in-flight prompt turn on *session*."""
        session.cancel_pending_permissions()
        with contextlib.suppress(Exception):
            await session.conn.cancel(session_id=session.acp_session_id)
        if session.active_prompt_task is not None and not session.active_prompt_task.done():
            session.active_prompt_task.cancel()

    async def close_session(self, project_id: UUID | None, session_id: str) -> bool:
        session = (
            self.get_session_by_id(session_id)
            if project_id is None
            else self.get_session(project_id, session_id)
        )
        if session is None:
            return False
        await self._teardown_session(session)
        return True

    async def _teardown_session(self, session: ManagedAgentSession) -> None:
        self._sessions.pop(session.id, None)
        self._tokens.pop(session.mcp_token, None)
        session.status = "closed"
        if session.recorder is not None:
            session.recorder.record_event("session_closed", {})
            session.recorder.write_meta(
                {**session.to_info().model_dump(mode="json"), "closed_at": datetime.now(UTC).isoformat()}
            )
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
