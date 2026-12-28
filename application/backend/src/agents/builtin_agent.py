# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Built-in Studio Assistant ACP agent backed by an OpenAI-compatible endpoint (e.g. OVMS)."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import acp
import httpx
from acp.schema import (
    AgentCapabilities,
    AgentMessageChunk,
    AgentThoughtChunk,
    DeleteSessionResponse,
    Implementation,
    InitializeResponse,
    ListSessionsResponse,
    LoadSessionResponse,
    McpCapabilities,
    NewSessionResponse,
    PermissionOption,
    PromptResponse,
    SessionCapabilities,
    SessionConfigOptionSelect,
    SessionConfigSelectOption,
    SessionDeleteCapabilities,
    SessionInfo,
    SessionListCapabilities,
    SetSessionConfigOptionResponse,
    TextContentBlock,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
    UserMessageChunk,
)
from loguru import logger

from agents.mcp_cli import call_mcp_tool, list_mcp_tools
from agents.prompts import build_studio_system_prompt

_DEFAULT_BASE_URL = "http://127.0.0.1:8000/v3"
_DEFAULT_MODEL = "OpenVINO/Qwen3-4B-int4-ov"
_MAX_TOOL_STEPS = 10
_MUTATING_TOOLS = frozenset(
    {
        "create_project",
        "create_robot",
        "create_camera",
        "create_environment",
        "update_robot",
        "update_camera",
        "update_environment",
    }
)


@dataclass
class _AssistantSession:
    session_id: str
    cwd: Path
    model: str
    mcp_url: str | None = None
    mcp_token: str | None = None
    title: str | None = None
    updated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    messages: list[dict[str, Any]] = field(default_factory=list)


_OPEN_TAGS: tuple[tuple[str, str], ...] = (
    ("<think>", "think"),
    ("<tool_call>", "tool_call"),
)
_CLOSE_TAGS: dict[str, str] = {
    "think": "</think>",
    "tool_call": "</tool_call>",
}
_MAX_TAG_LEN = max(len(t) for t, _ in _OPEN_TAGS)


class _InlineTagStreamParser:
    """Incrementally separates <think> and <tool_call> blocks from streamed assistant text."""

    def __init__(self) -> None:
        self._state: str = "text"
        self._buf: str = ""
        self._tool_buf: list[str] = []
        self.parsed_tool_calls: list[dict[str, Any]] = []

    def feed(self, chunk: str) -> list[tuple[str, str]]:
        self._buf += chunk
        return self._drain(flush=False)

    def flush(self) -> list[tuple[str, str]]:
        return self._drain(flush=True)

    def _drain(self, *, flush: bool) -> list[tuple[str, str]]:
        events: list[tuple[str, str]] = []
        while self._buf:
            progressed = (
                self._drain_text(events, flush=flush)
                if self._state == "text"
                else self._drain_tagged(events, flush=flush)
            )
            if not progressed:
                break
        return events

    def _drain_text(self, events: list[tuple[str, str]], *, flush: bool) -> bool:
        next_pos = -1
        matched_tag = ""
        next_state = ""
        for tag, state in _OPEN_TAGS:
            pos = self._buf.find(tag)
            if pos != -1 and (next_pos == -1 or pos < next_pos):
                next_pos = pos
                matched_tag = tag
                next_state = state

        if next_pos != -1:
            if next_pos > 0:
                events.append(("text", self._buf[:next_pos]))
            self._buf = self._buf[next_pos + len(matched_tag) :]
            self._state = next_state
            if next_state == "tool_call":
                self._tool_buf = []
            return True

        if flush:
            events.append(("text", self._buf))
            self._buf = ""
            return False

        safe = len(self._buf) - (_MAX_TAG_LEN - 1)
        if safe > 0:
            events.append(("text", self._buf[:safe]))
            self._buf = self._buf[safe:]
        return False

    def _drain_tagged(self, events: list[tuple[str, str]], *, flush: bool) -> bool:
        close_tag = _CLOSE_TAGS[self._state]
        end_pos = self._buf.find(close_tag)
        if end_pos != -1:
            self._append_tagged_segment(events, self._buf[:end_pos], complete=True)
            self._buf = self._buf[end_pos + len(close_tag) :]
            self._state = "text"
            return True

        if flush:
            self._append_tagged_segment(events, self._buf, complete=True)
            self._buf = ""
            return False

        safe = len(self._buf) - (len(close_tag) - 1)
        if safe > 0:
            self._append_tagged_segment(events, self._buf[:safe], complete=False)
            self._buf = self._buf[safe:]
        return False

    def _append_tagged_segment(self, events: list[tuple[str, str]], segment: str, *, complete: bool) -> None:
        if self._state == "think":
            if segment:
                events.append(("thought", segment))
            return
        self._tool_buf.append(segment)
        if complete:
            self._record_tool_call("".join(self._tool_buf))
            self._tool_buf = []

    def _record_tool_call(self, raw_body: str) -> None:
        stripped = raw_body.strip()
        if not stripped:
            return
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            logger.debug("Ignoring malformed inline <tool_call> block: {}", stripped[:200])
            return
        if not isinstance(parsed, dict) or not isinstance(parsed.get("name"), str):
            return
        arguments = parsed.get("arguments", {})
        args_str = arguments if isinstance(arguments, str) else json.dumps(arguments)
        self.parsed_tool_calls.append(
            {
                "id": f"inline_{uuid4().hex[:8]}",
                "type": "function",
                "function": {"name": parsed["name"], "arguments": args_str},
            }
        )


def _extract_prompt_text(prompt: list[Any]) -> str:
    parts: list[str] = []
    for block in prompt:
        text = getattr(block, "text", None)
        if isinstance(text, str) and text:
            parts.append(text)
    return "\n".join(parts)


def _extract_mcp_endpoint(mcp_servers: list[Any] | None) -> tuple[str | None, str | None]:
    for server in mcp_servers or []:
        url = getattr(server, "url", None)
        if not isinstance(url, str) or not url:
            continue
        token: str | None = None
        for header in getattr(server, "headers", None) or []:
            name = getattr(header, "name", "")
            value = getattr(header, "value", "")
            if (
                isinstance(name, str)
                and name.lower() == "authorization"
                and isinstance(value, str)
                and value.lower().startswith("bearer ")
            ):
                token = value[7:].strip()
        return url, token
    return os.environ.get("STUDIO_MCP_URL") or None, os.environ.get("STUDIO_MCP_TOKEN") or None


def _mcp_tools_to_openai(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for tool in tools:
        name = tool.get("name")
        if not isinstance(name, str):
            continue
        converted.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": str(tool.get("description", "")),
                    "parameters": tool.get("inputSchema") or {"type": "object", "properties": {}},
                },
            }
        )
    return converted


class BuiltinStudioAgent:
    """Minimal ACP agent speaking to an OpenAI-compatible server and Studio's MCP server."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        default_model: str | None = None,
    ) -> None:
        raw_base = base_url if base_url is not None else os.environ.get("STUDIO_ASSISTANT_BASE_URL", _DEFAULT_BASE_URL)
        self._base_url = raw_base.rstrip("/") or _DEFAULT_BASE_URL
        self._api_key = api_key if api_key is not None else (os.environ.get("STUDIO_ASSISTANT_API_KEY") or None)
        raw_model = (
            default_model if default_model is not None else os.environ.get("STUDIO_ASSISTANT_MODEL", _DEFAULT_MODEL)
        )
        self._default_model = raw_model.strip() or _DEFAULT_MODEL
        self._conn: Any = None
        self._sessions: dict[str, _AssistantSession] = {}
        self._cancelled: set[str] = set()

    def on_connect(self, conn: Any) -> None:
        self._conn = conn

    def _auth_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _sessions_dir(self, cwd: Path) -> Path:
        path = cwd / ".studio-assistant" / "sessions"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _session_file(self, cwd: Path, session_id: str) -> Path:
        safe_id = Path(session_id).name
        return self._sessions_dir(cwd) / f"{safe_id}.json"

    def _save_session(self, session: _AssistantSession) -> None:
        session.updated_at = datetime.now(UTC).isoformat()
        payload = {
            "session_id": session.session_id,
            "cwd": str(session.cwd),
            "model": session.model,
            "title": session.title,
            "updated_at": session.updated_at,
            "messages": session.messages,
        }
        self._session_file(session.cwd, session.session_id).write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )

    async def _discover_models(self, current_model: str) -> list[str]:
        models: list[str] = []
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(f"{self._base_url}/models", headers=self._auth_headers())
                if resp.status_code == 200:
                    data = resp.json().get("data", [])
                    if isinstance(data, list):
                        models = [m["id"] for m in data if isinstance(m, dict) and isinstance(m.get("id"), str)]
        except Exception as exc:
            logger.debug("Could not query models from {}: {}", self._base_url, exc)
        if current_model and current_model not in models:
            models.insert(0, current_model)
        return models or [self._default_model]

    async def _build_config_options(self, current_model: str) -> list[SessionConfigOptionSelect]:
        models = await self._discover_models(current_model)
        return [
            SessionConfigOptionSelect(
                id="model",
                name="Model",
                category="model",
                type="select",
                current_value=current_model,
                options=[SessionConfigSelectOption(value=m, name=m) for m in models],
            )
        ]

    async def initialize(self, protocol_version: int, **_kwargs: Any) -> InitializeResponse:
        return InitializeResponse(
            protocol_version=protocol_version,
            agent_capabilities=AgentCapabilities(
                load_session=True,
                mcp_capabilities=McpCapabilities(http=True),
                session_capabilities=SessionCapabilities(
                    list=SessionListCapabilities(),
                    delete=SessionDeleteCapabilities(),
                ),
            ),
            agent_info=Implementation(name="Studio Assistant", version="0.1.0"),
        )

    async def new_session(
        self,
        cwd: str,
        mcp_servers: list[Any] | None = None,
        **_kwargs: Any,
    ) -> NewSessionResponse:
        session_id = f"studio-{uuid4().hex[:12]}"
        mcp_url, mcp_token = _extract_mcp_endpoint(mcp_servers)
        session = _AssistantSession(
            session_id=session_id,
            cwd=Path(cwd),
            model=self._default_model,
            mcp_url=mcp_url,
            mcp_token=mcp_token,
        )
        self._sessions[session_id] = session
        self._save_session(session)
        return NewSessionResponse(
            session_id=session_id,
            config_options=await self._build_config_options(session.model),
        )

    async def list_sessions(self, cwd: str | None = None, **_kwargs: Any) -> ListSessionsResponse:
        if not cwd:
            return ListSessionsResponse(sessions=[])
        sessions_dir = Path(cwd) / ".studio-assistant" / "sessions"
        if not sessions_dir.is_dir():
            return ListSessionsResponse(sessions=[])
        found: list[SessionInfo] = []
        for file_path in sorted(sessions_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                data = json.loads(file_path.read_text(encoding="utf-8"))
                found.append(
                    SessionInfo(
                        session_id=str(data["session_id"]),
                        cwd=str(data.get("cwd", cwd)),
                        title=data.get("title"),
                        updated_at=data.get("updated_at"),
                    )
                )
            except Exception as exc:
                logger.debug("Skipping unreadable session file {}: {}", file_path, exc)
                continue
        return ListSessionsResponse(sessions=found)

    async def load_session(
        self,
        cwd: str,
        session_id: str,
        mcp_servers: list[Any] | None = None,
        **_kwargs: Any,
    ) -> LoadSessionResponse:
        file_path = self._session_file(Path(cwd), session_id)
        data = json.loads(file_path.read_text(encoding="utf-8"))
        mcp_url, mcp_token = _extract_mcp_endpoint(mcp_servers)
        session = _AssistantSession(
            session_id=session_id,
            cwd=Path(cwd),
            model=str(data.get("model") or self._default_model),
            mcp_url=mcp_url,
            mcp_token=mcp_token,
            title=data.get("title"),
            updated_at=str(data.get("updated_at") or datetime.now(UTC).isoformat()),
            messages=list(data.get("messages") or []),
        )
        self._sessions[session_id] = session

        for msg in session.messages:
            role = msg.get("role")
            content = msg.get("content")
            if role == "user" and isinstance(content, str) and content:
                await self._conn.session_update(
                    session_id=session_id,
                    update=UserMessageChunk(
                        session_update="user_message_chunk",
                        content=TextContentBlock(type="text", text=content),
                    ),
                )
            elif role == "assistant" and isinstance(content, str) and content:
                await self._conn.session_update(
                    session_id=session_id,
                    update=AgentMessageChunk(
                        session_update="agent_message_chunk",
                        content=TextContentBlock(type="text", text=content),
                    ),
                )

        return LoadSessionResponse(config_options=await self._build_config_options(session.model))

    async def delete_session(self, session_id: str, **_kwargs: Any) -> DeleteSessionResponse:
        session = self._sessions.pop(session_id, None)
        if session is not None:
            path = self._session_file(session.cwd, session_id)
            if path.is_file():
                path.unlink()
        else:
            candidate = self._session_file(Path.cwd(), session_id)
            if candidate.is_file():
                candidate.unlink()
        return DeleteSessionResponse()

    async def set_config_option(
        self,
        config_id: str,
        session_id: str,
        value: str | bool,
        **_kwargs: Any,
    ) -> SetSessionConfigOptionResponse:
        session = self._sessions.get(session_id)
        if session is not None and config_id == "model" and isinstance(value, str):
            session.model = value
            self._save_session(session)
        current_model = session.model if session is not None else self._default_model
        return SetSessionConfigOptionResponse(config_options=await self._build_config_options(current_model))

    async def cancel(self, session_id: str, **_kwargs: Any) -> None:
        self._cancelled.add(session_id)

    async def _fetch_openai_tools(self, session: _AssistantSession) -> list[dict[str, Any]]:
        if not session.mcp_url or not session.mcp_token:
            return []
        try:
            tools = await asyncio.to_thread(list_mcp_tools, session.mcp_url, session.mcp_token)
            return _mcp_tools_to_openai(tools)
        except Exception:
            return []

    async def _emit_parsed_events(
        self,
        session_id: str,
        events: list[tuple[str, str]],
        content_parts: list[str],
    ) -> None:
        for kind, text in events:
            if not text:
                continue
            if kind == "thought":
                await self._conn.session_update(
                    session_id=session_id,
                    update=AgentThoughtChunk(
                        session_update="agent_thought_chunk",
                        content=TextContentBlock(type="text", text=text),
                    ),
                )
            else:
                content_parts.append(text)
                await self._conn.session_update(
                    session_id=session_id,
                    update=AgentMessageChunk(
                        session_update="agent_message_chunk",
                        content=TextContentBlock(type="text", text=text),
                    ),
                )

    @staticmethod
    def _accumulate_tool_call_deltas(
        tool_calls_by_index: dict[int, dict[str, Any]],
        deltas: list[dict[str, Any]],
    ) -> None:
        for tc_delta in deltas:
            idx = int(tc_delta.get("index", 0))
            acc = tool_calls_by_index.setdefault(
                idx,
                {
                    "id": f"call_{idx}_{uuid4().hex[:6]}",
                    "type": "function",
                    "function": {"name": "", "arguments": ""},
                },
            )
            if tc_delta.get("id"):
                acc["id"] = str(tc_delta["id"])
            fn_delta = tc_delta.get("function") or {}
            if fn_delta.get("name"):
                acc["function"]["name"] += str(fn_delta["name"])
            if fn_delta.get("arguments"):
                acc["function"]["arguments"] += str(fn_delta["arguments"])

    async def _consume_sse_stream(
        self,
        resp: httpx.Response,
        session_id: str,
    ) -> tuple[str, list[dict[str, Any]]]:
        content_parts: list[str] = []
        tool_calls_by_index: dict[int, dict[str, Any]] = {}
        parser = _InlineTagStreamParser()

        async for line in resp.aiter_lines():
            if session_id in self._cancelled:
                break
            if not line.startswith("data:"):
                continue
            chunk_str = line[5:].strip()
            if not chunk_str or chunk_str == "[DONE]":
                continue
            try:
                parsed_chunk = json.loads(chunk_str)
            except json.JSONDecodeError:
                logger.debug("Skipping non-JSON SSE chunk: {}", chunk_str[:200])
                continue
            choices = parsed_chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}

            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            if isinstance(reasoning, str) and reasoning:
                await self._emit_parsed_events(session_id, [("thought", reasoning)], content_parts)

            token = delta.get("content")
            if isinstance(token, str) and token:
                await self._emit_parsed_events(session_id, parser.feed(token), content_parts)

            self._accumulate_tool_call_deltas(tool_calls_by_index, delta.get("tool_calls") or [])

        await self._emit_parsed_events(session_id, parser.flush(), content_parts)

        ordered_tools = [tool_calls_by_index[i] for i in sorted(tool_calls_by_index)]
        if not ordered_tools and parser.parsed_tool_calls:
            ordered_tools = parser.parsed_tool_calls
        return "".join(content_parts).strip(), ordered_tools

    async def _stream_chat_completion(
        self,
        session: _AssistantSession,
        openai_tools: list[dict[str, Any]],
    ) -> tuple[str, list[dict[str, Any]]]:
        has_project = os.environ.get("STUDIO_HAS_PROJECT", "1") == "1"
        payload: dict[str, Any] = {
            "model": session.model,
            "messages": [
                {"role": "system", "content": build_studio_system_prompt(has_project=has_project)},
                *session.messages,
            ],
            "stream": True,
        }
        if openai_tools:
            payload["tools"] = openai_tools

        async with (
            httpx.AsyncClient(timeout=180.0) as client,
            client.stream(
                "POST",
                f"{self._base_url}/chat/completions",
                headers=self._auth_headers(),
                json=payload,
            ) as resp,
        ):
            if resp.status_code >= 400:
                err_body = (await resp.aread()).decode("utf-8", errors="replace").strip()
                raise RuntimeError(
                    f"LLM endpoint {self._base_url}/chat/completions returned HTTP {resp.status_code}: {err_body[:600]}"
                )
            if "text/event-stream" in resp.headers.get("content-type", "").lower():
                return await self._consume_sse_stream(resp, session.session_id)

            raw = await resp.aread()
            choices = json.loads(raw.decode("utf-8")).get("choices") or []
            if not choices:
                return "", []
            message = choices[0].get("message") or {}
            content_parts: list[str] = []
            reasoning = message.get("reasoning_content") or message.get("reasoning")
            if isinstance(reasoning, str) and reasoning:
                await self._emit_parsed_events(session.session_id, [("thought", reasoning)], content_parts)

            parser = _InlineTagStreamParser()
            raw_text = str(message.get("content") or "")
            if raw_text:
                await self._emit_parsed_events(session.session_id, parser.feed(raw_text), content_parts)
                await self._emit_parsed_events(session.session_id, parser.flush(), content_parts)

            tool_calls = list(message.get("tool_calls") or [])
            if not tool_calls and parser.parsed_tool_calls:
                tool_calls = parser.parsed_tool_calls
            return "".join(content_parts).strip(), tool_calls

    async def _execute_tool_call(self, session: _AssistantSession, tool_call: dict[str, Any]) -> dict[str, Any]:
        call_id = str(tool_call.get("id") or f"call_{uuid4().hex[:8]}")
        fn = tool_call.get("function") or {}
        tool_name = str(fn.get("name") or "")
        raw_args = fn.get("arguments", "{}")
        display_input: Any
        try:
            parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            if not isinstance(parsed_args, dict):
                parsed_args = {}
            display_input = parsed_args
        except Exception:
            parsed_args = {}
            display_input = raw_args

        await self._conn.session_update(
            session_id=session.session_id,
            update=ToolCallStart(
                session_update="tool_call",
                tool_call_id=call_id,
                title=tool_name,
                name=tool_name,
                status="in_progress",
                raw_input=display_input,
            ),
        )

        needs_approval = tool_name in _MUTATING_TOOLS or (
            tool_name == "call_studio_api" and str(parsed_args.get("method", "GET")).strip().upper() != "GET"
        )
        if needs_approval:
            perm = await self._conn.request_permission(
                session_id=session.session_id,
                tool_call=ToolCallUpdate(tool_call_id=call_id, title=f"Run {tool_name}", raw_input=display_input),
                options=[
                    PermissionOption(option_id="allow", name="Allow", kind="allow_once"),
                    PermissionOption(option_id="deny", name="Deny", kind="reject_once"),
                ],
            )
            if getattr(perm.outcome, "option_id", None) != "allow":
                denied = {"error": f"User denied tool '{tool_name}'."}
                await self._conn.session_update(
                    session_id=session.session_id,
                    update=ToolCallProgress(
                        session_update="tool_call_update",
                        tool_call_id=call_id,
                        status="failed",
                        raw_output=denied,
                    ),
                )
                return {"role": "tool", "tool_call_id": call_id, "content": json.dumps(denied)}

        if not session.mcp_url or not session.mcp_token:
            output: dict[str, Any] = {"error": "Studio MCP server is not configured."}
            status = "failed"
        else:
            try:
                output = await asyncio.to_thread(
                    call_mcp_tool, session.mcp_url, session.mcp_token, tool_name, parsed_args
                )
                status = "completed"
            except Exception as exc:
                output = {"error": str(exc)}
                status = "failed"

        await self._conn.session_update(
            session_id=session.session_id,
            update=ToolCallProgress(
                session_update="tool_call_update",
                tool_call_id=call_id,
                status=status,
                raw_output=output,
            ),
        )
        return {"role": "tool", "tool_call_id": call_id, "content": json.dumps(output)}

    async def prompt(self, prompt: list[Any], session_id: str, **_kwargs: Any) -> PromptResponse:
        session = self._sessions.get(session_id)
        if session is None:
            raise ValueError(f"Unknown session '{session_id}'")

        self._cancelled.discard(session_id)
        user_text = _extract_prompt_text(prompt)
        if not session.title and user_text:
            session.title = user_text.splitlines()[0][:80]
        session.messages.append({"role": "user", "content": user_text})
        self._save_session(session)

        openai_tools = await self._fetch_openai_tools(session)

        for _ in range(_MAX_TOOL_STEPS):
            if session_id in self._cancelled:
                return PromptResponse(stop_reason="cancelled")

            try:
                content, tool_calls = await self._stream_chat_completion(session, openai_tools)
            except httpx.ConnectError as exc:
                raise acp.RequestError(
                    -32603,
                    f"Could not connect to LLM endpoint {self._base_url}: {exc}",
                ) from exc
            except httpx.TimeoutException as exc:
                raise acp.RequestError(
                    -32603,
                    f"Timed out waiting for LLM endpoint {self._base_url}: {exc}",
                ) from exc
            except Exception as exc:
                logger.exception("Studio Assistant chat completion failed")
                raise acp.RequestError(-32603, str(exc)) from exc

            assistant_entry: dict[str, Any] = {"role": "assistant", "content": content}
            if tool_calls:
                assistant_entry["tool_calls"] = tool_calls
            session.messages.append(assistant_entry)
            self._save_session(session)

            if not tool_calls:
                return PromptResponse(stop_reason="end_turn")

            for tc in tool_calls:
                if session_id in self._cancelled:
                    return PromptResponse(stop_reason="cancelled")
                tool_msg = await self._execute_tool_call(session, tc)
                session.messages.append(tool_msg)
            self._save_session(session)

        return PromptResponse(stop_reason="end_turn")


if __name__ == "__main__":
    asyncio.run(acp.run_agent(BuiltinStudioAgent()))  # type: ignore[arg-type]
