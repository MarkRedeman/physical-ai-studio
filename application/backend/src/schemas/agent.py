# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Schemas for ACP agent discovery, sessions, and WebSocket streaming."""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

AgentAvailability = Literal["available", "missing_binary", "disabled"]
AgentSessionStatus = Literal["starting", "ready", "busy", "closed", "error"]


class AgentInfo(BaseModel):
    """Metadata and availability of an ACP-compatible agent."""

    id: str = Field(..., description="Stable identifier for the agent (e.g. 'opencode').")
    name: str = Field(..., description="Human-readable display name.")
    description: str = Field(..., description="Short summary of the agent.")
    command: str = Field(..., description="Command line used to start the agent in ACP mode.")
    status: AgentAvailability = Field(..., description="Whether the agent can be launched on this machine.")
    status_detail: str | None = Field(default=None, description="Optional diagnostic message when unavailable.")
    enabled: bool = Field(default=False, description="Whether the user has enabled this agent integration.")


class CreateAgentSessionRequest(BaseModel):
    """Request payload to start a new ACP agent session or resume a previous one."""

    agent_id: str = Field(default="opencode", description="Identifier of the agent to launch.")
    resume_session_id: str | None = Field(
        default=None,
        description="Optional ACP session ID to load/resume instead of starting a fresh session.",
    )
    project_id: UUID | None = Field(
        default=None,
        description="Optional project scope when creating a session via the global endpoint.",
    )


class PreviousAgentSessionInfo(BaseModel):
    """Summary of a previously saved ACP session that can be resumed."""

    session_id: str
    agent_id: str
    title: str | None = None
    updated_at: str | None = None
    cwd: str | None = None


class AgentConfigOptionChoice(BaseModel):
    """A selectable value for an ACP session configuration option."""

    value: str
    name: str
    description: str | None = None


class AgentConfigOption(BaseModel):
    """A session-level configuration option exposed by an ACP agent (e.g. model, mode, effort)."""

    id: str
    name: str
    category: str | None = None
    current_value: str
    options: list[AgentConfigOptionChoice] = Field(default_factory=list)


class AgentSessionInfo(BaseModel):
    """Public metadata for an active ACP agent session."""

    id: str = Field(..., description="Studio-assigned session identifier.")
    project_id: UUID | None = Field(default=None, description="Project this session is scoped to, if any.")
    agent_id: str = Field(..., description="Agent registry identifier.")
    agent_name: str = Field(..., description="Display name reported by the agent or registry.")
    acp_session_id: str = Field(..., description="Session ID returned by the ACP agent.")
    cwd: str = Field(..., description="Working directory for the session.")
    status: AgentSessionStatus = Field(..., description="Current lifecycle status of the session.")
    created_at: datetime = Field(..., description="UTC timestamp when the session was created.")
    config_options: list[AgentConfigOption] = Field(
        default_factory=list,
        description="Available session configuration options reported by the agent (such as model and mode).",
    )


class PermissionOptionInfo(BaseModel):
    """An approval option offered by an ACP agent permission request."""

    option_id: str
    name: str
    kind: str


class AgentDocContentResponse(BaseModel):
    """Rendered documentation page returned for inline StudioCardDocumentation visualization."""

    path: str
    title: str
    content: str
    url: str


class AgentServerEvent(BaseModel):
    """Envelope for events pushed from the backend to the UI over WebSocket."""

    type: Literal[
        "session_ready",
        "config_options_update",
        "user_message_chunk",
        "agent_message_chunk",
        "agent_thought_chunk",
        "tool_call_start",
        "tool_call_progress",
        "permission_request",
        "turn_complete",
        "studio_invalidate",
        "error",
    ]
    data: dict[str, Any] = Field(default_factory=dict)
