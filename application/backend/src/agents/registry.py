# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Registry of ACP-compatible agent harnesses supported by Studio."""

from __future__ import annotations

import shutil
import sys
from dataclasses import dataclass

from schemas.agent import AgentInfo


@dataclass(frozen=True, slots=True)
class LaunchCandidate:
    """An executable and argument vector that can launch an ACP agent."""

    binary: str
    args: tuple[str, ...] = ()

    @property
    def command_display(self) -> str:
        """Human-readable command string."""
        return " ".join((self.binary, *self.args))


@dataclass(frozen=True, slots=True)
class AgentDefinition:
    """Launch specification for an ACP-speaking agent."""

    id: str
    name: str
    description: str
    candidates: tuple[LaunchCandidate, ...]
    install_hint: str | None = None

    @property
    def command_display(self) -> str:
        """Primary command string for display when unavailable."""
        return self.candidates[0].command_display if self.candidates else ""


DEFAULT_AGENTS: tuple[AgentDefinition, ...] = (
    AgentDefinition(
        id="studio-assistant",
        name="Studio Assistant (Built-in)",
        description=(
            "Built-in fallback ACP agent using an OpenAI-compatible server (defaults to OpenVINO Model Server)."
        ),
        candidates=(LaunchCandidate(binary=sys.executable, args=("-m", "agents.builtin_agent")),),
    ),
    AgentDefinition(
        id="opencode",
        name="OpenCode",
        description="Open-source coding agent running locally via `opencode acp`.",
        candidates=(LaunchCandidate(binary="opencode", args=("acp",)),),
        install_hint="Install OpenCode so `opencode` is on PATH (https://opencode.ai).",
    ),
    AgentDefinition(
        id="claude-code",
        name="Claude Code",
        description="Anthropic Claude Code running via the official ACP adapter (`claude-agent-acp`).",
        candidates=(
            LaunchCandidate(binary="claude-agent-acp"),
            LaunchCandidate(binary="npx", args=("-y", "@agentclientprotocol/claude-agent-acp")),
        ),
        install_hint=(
            "Install `@agentclientprotocol/claude-agent-acp` globally or ensure `npx` is on PATH."
        ),
    ),
    AgentDefinition(
        id="pi",
        name="Pi",
        description="Pi coding agent running via the `pi-acp` ACP adapter.",
        candidates=(
            LaunchCandidate(binary="pi-acp"),
            LaunchCandidate(binary="npx", args=("-y", "pi-acp")),
        ),
        install_hint="Install `pi-acp` globally (`npm i -g pi-acp`) or ensure `npx` is on PATH.",
    ),
)


class AgentRegistry:
    """Discovers and resolves configured ACP agent definitions."""

    def __init__(self, definitions: tuple[AgentDefinition, ...] = DEFAULT_AGENTS) -> None:
        self._definitions: dict[str, AgentDefinition] = {d.id: d for d in definitions}

    def get(self, agent_id: str) -> AgentDefinition | None:
        """Return the definition for *agent_id*, or None if unknown."""
        return self._definitions.get(agent_id)

    def resolve_launch(self, definition: AgentDefinition) -> tuple[str, tuple[str, ...], LaunchCandidate] | None:
        """Return the first resolvable ``(binary_path, args, candidate)`` on PATH."""
        for candidate in definition.candidates:
            resolved = shutil.which(candidate.binary)
            if resolved is not None:
                return resolved, candidate.args, candidate
        return None

    def list_agents(
        self,
        *,
        enabled: bool = True,
        disabled_reason: str | None = None,
        enabled_ids: set[str] | None = None,
    ) -> list[AgentInfo]:
        """Return availability metadata for all registered agents."""
        result: list[AgentInfo] = []
        active_ids = enabled_ids if enabled_ids is not None else set()
        for definition in self._definitions.values():
            is_enabled = definition.id in active_ids
            if not enabled:
                result.append(
                    AgentInfo(
                        id=definition.id,
                        name=definition.name,
                        description=definition.description,
                        command=definition.command_display,
                        status="disabled",
                        status_detail=disabled_reason,
                        enabled=is_enabled,
                    )
                )
                continue

            resolved = self.resolve_launch(definition)
            if resolved is None:
                result.append(
                    AgentInfo(
                        id=definition.id,
                        name=definition.name,
                        description=definition.description,
                        command=definition.command_display,
                        status="missing_binary",
                        status_detail=definition.install_hint
                        or f"Executable '{definition.command_display}' was not found on PATH.",
                        enabled=is_enabled,
                    )
                )
            else:
                binary_path, _args, candidate = resolved
                result.append(
                    AgentInfo(
                        id=definition.id,
                        name=definition.name,
                        description=definition.description,
                        command=candidate.command_display,
                        status="available",
                        status_detail=binary_path,
                        enabled=is_enabled,
                    )
                )
        return result
