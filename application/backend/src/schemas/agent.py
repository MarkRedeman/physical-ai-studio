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


class CreateAgentSessionRequest(BaseModel):
    """Request payload to start a new ACP agent session."""

    agent_id: str = Field(default="opencode", description="Identifier of the agent to launch.")


class AgentSessionInfo(BaseModel):
    """Public metadata for an active ACP agent session."""

    id: str = Field(..., description="Studio-assigned session identifier.")
    project_id: UUID = Field(..., description="Project this session is scoped to.")
    agent_id: str = Field(..., description="Agent registry identifier.")
    agent_name: str = Field(..., description="Display name reported by the agent or registry.")
    acp_session_id: str = Field(..., description="Session ID returned by the ACP agent.")
    cwd: str = Field(..., description="Working directory for the session.")
    status: AgentSessionStatus = Field(..., description="Current lifecycle status of the session.")
    created_at: datetime = Field(..., description="UTC timestamp when the session was created.")


class PermissionOptionInfo(BaseModel):
    """An approval option offered by an ACP agent permission request."""

    option_id: str
    name: str
    kind: str


class AgentServerEvent(BaseModel):
    """Envelope for events pushed from the backend to the UI over WebSocket."""

    type: Literal[
        "session_ready",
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
