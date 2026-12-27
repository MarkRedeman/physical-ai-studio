# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Registry of ACP-compatible agent harnesses supported by Studio."""

from __future__ import annotations

import shutil
from dataclasses import dataclass

from schemas.agent import AgentInfo


@dataclass(frozen=True, slots=True)
class AgentDefinition:
    """Launch specification for an ACP-speaking agent."""

    id: str
    name: str
    description: str
    binary: str
    args: tuple[str, ...] = ()

    @property
    def command_display(self) -> str:
        """Human-readable command string."""
        return " ".join((self.binary, *self.args))


DEFAULT_AGENTS: tuple[AgentDefinition, ...] = (
    AgentDefinition(
        id="opencode",
        name="OpenCode",
        description="Open-source coding agent running locally via `opencode acp`.",
        binary="opencode",
        args=("acp",),
    ),
)


class AgentRegistry:
    """Discovers and resolves configured ACP agent definitions."""

    def __init__(self, definitions: tuple[AgentDefinition, ...] = DEFAULT_AGENTS) -> None:
        self._definitions: dict[str, AgentDefinition] = {d.id: d for d in definitions}

    def get(self, agent_id: str) -> AgentDefinition | None:
        """Return the definition for *agent_id*, or None if unknown."""
        return self._definitions.get(agent_id)

    def resolve_binary(self, definition: AgentDefinition) -> str | None:
        """Locate the agent executable on PATH."""
        return shutil.which(definition.binary)

    def list_agents(self, *, enabled: bool = True, disabled_reason: str | None = None) -> list[AgentInfo]:
        """Return availability metadata for all registered agents."""
        result: list[AgentInfo] = []
        for definition in self._definitions.values():
            if not enabled:
                result.append(
                    AgentInfo(
                        id=definition.id,
                        name=definition.name,
                        description=definition.description,
                        command=definition.command_display,
                        status="disabled",
                        status_detail=disabled_reason,
                    )
                )
                continue

            resolved = self.resolve_binary(definition)
            if resolved is None:
                result.append(
                    AgentInfo(
                        id=definition.id,
                        name=definition.name,
                        description=definition.description,
                        command=definition.command_display,
                        status="missing_binary",
                        status_detail=f"Executable '{definition.binary}' was not found on PATH.",
                    )
                )
            else:
                result.append(
                    AgentInfo(
                        id=definition.id,
                        name=definition.name,
                        description=definition.description,
                        command=definition.command_display,
                        status="available",
                        status_detail=resolved,
                    )
                )
        return result
