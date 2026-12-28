# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the ACP agent registry, session manager, and Studio MCP server."""

from __future__ import annotations

import asyncio
import sys
import textwrap
from typing import TYPE_CHECKING
from uuid import uuid4

if TYPE_CHECKING:
    from pathlib import Path

import httpx
import pytest

from agents.manager import AcpSessionManager
from agents.mcp_server import AuthenticatedMcpAsgiApp, StudioMcpContext, create_studio_mcp_server
from agents.registry import DEFAULT_AGENTS, AgentDefinition, AgentRegistry, LaunchCandidate
from settings import Settings

_MOCK_ACP_AGENT_SCRIPT = textwrap.dedent(
    """
    import asyncio
    import acp
    from acp.schema import (
        AgentCapabilities,
        AgentMessageChunk,
        DeleteSessionResponse,
        FileEditToolCallContent,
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


    class MockAgent(acp.Agent):
        def __init__(self) -> None:
            self._conn = None
            self._model = "model-a"
            self._deleted: set[str] = set()

        def on_connect(self, conn) -> None:
            self._conn = conn

        def _config_options(self):
            return [
                SessionConfigOptionSelect(
                    id="model",
                    name="Model",
                    category="model",
                    type="select",
                    current_value=self._model,
                    options=[
                        SessionConfigSelectOption(value="model-a", name="Model A"),
                        SessionConfigSelectOption(value="model-b", name="Model B"),
                    ],
                )
            ]

        async def initialize(self, protocol_version: int, **kwargs):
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
                agent_info=Implementation(name="MockACP", version="0.1.0"),
            )

        async def list_sessions(self, cwd=None, **kwargs):
            sessions = []
            if "prev-sess-1" not in self._deleted:
                sessions.append(SessionInfo(session_id="prev-sess-1", cwd=cwd or "/tmp", title="Camera debug"))
            return ListSessionsResponse(sessions=sessions)

        async def delete_session(self, session_id: str, **kwargs):
            self._deleted.add(session_id)
            return DeleteSessionResponse()

        async def new_session(self, cwd: str, mcp_servers=None, **kwargs):
            return NewSessionResponse(session_id="mock-sess-1", config_options=self._config_options())

        async def load_session(self, cwd: str, session_id: str, mcp_servers=None, **kwargs):
            await self._conn.session_update(
                session_id=session_id,
                update=UserMessageChunk(
                    session_update="user_message_chunk",
                    content=TextContentBlock(type="text", text="Previous question"),
                ),
            )
            await self._conn.session_update(
                session_id=session_id,
                update=AgentMessageChunk(
                    session_update="agent_message_chunk",
                    content=TextContentBlock(type="text", text="Previous answer"),
                ),
            )
            return LoadSessionResponse(config_options=self._config_options())

        async def set_config_option(self, config_id: str, session_id: str, value, **kwargs):
            if config_id == "model" and isinstance(value, str):
                self._model = value
            return SetSessionConfigOptionResponse(config_options=self._config_options())

        async def prompt(self, prompt, session_id: str, **kwargs):
            text = prompt[0].text if prompt else ""
            await self._conn.session_update(
                session_id=session_id,
                update=ToolCallStart(
                    session_update="tool_call",
                    tool_call_id="tc-1",
                    title="Inspect hardware",
                    name="discover_serial_ports",
                    status="in_progress",
                ),
            )
            perm = await self._conn.request_permission(
                session_id=session_id,
                tool_call=ToolCallUpdate(tool_call_id="tc-1", title="Inspect hardware"),
                options=[
                    PermissionOption(option_id="allow", name="Allow", kind="allow_once"),
                    PermissionOption(option_id="deny", name="Deny", kind="reject_once"),
                ],
            )
            outcome = getattr(perm.outcome, "option_id", "denied")
            await self._conn.session_update(
                session_id=session_id,
                update=ToolCallProgress(
                    session_update="tool_call_update",
                    tool_call_id="tc-1",
                    status="completed",
                    raw_output={"ports": ["/dev/ttyACM0"]},
                    content=[
                        FileEditToolCallContent(
                            type="diff",
                            path="config.yaml",
                            old_text="port: /dev/ttyUSB0\\n",
                            new_text="port: /dev/ttyACM0\\n",
                        )
                    ],
                ),
            )
            await self._conn.session_update(
                session_id=session_id,
                update=AgentMessageChunk(
                    session_update="agent_message_chunk",
                    content=TextContentBlock(type="text", text=f"Echo({outcome}): {text}"),
                ),
            )
            return PromptResponse(stop_reason="end_turn")


    asyncio.run(acp.run_agent(MockAgent()))
    """
)


def test_agent_registry_status_and_fallback() -> None:
    default_ids = [d.id for d in DEFAULT_AGENTS]
    assert default_ids == ["studio-assistant", "opencode", "claude-code", "pi"]

    registry = AgentRegistry(
        definitions=(
            AgentDefinition(
                id="present",
                name="Present",
                description="ok",
                candidates=(LaunchCandidate(binary=sys.executable),),
            ),
            AgentDefinition(
                id="fallback",
                name="Fallback",
                description="falls back to second candidate",
                candidates=(
                    LaunchCandidate(binary="__nonexistent_primary__"),
                    LaunchCandidate(binary=sys.executable, args=("-V",)),
                ),
            ),
            AgentDefinition(
                id="missing",
                name="Missing",
                description="nope",
                candidates=(LaunchCandidate(binary="__nonexistent_acp_bin__"),),
                install_hint="Install missing agent.",
            ),
        )
    )
    agents = {a.id: a for a in registry.list_agents(enabled=True)}
    assert agents["present"].status == "available"
    assert agents["fallback"].status == "available"
    assert agents["fallback"].command == f"{sys.executable} -V"
    assert agents["missing"].status == "missing_binary"
    assert agents["missing"].status_detail == "Install missing agent."

    disabled = registry.list_agents(enabled=False, disabled_reason="non-loopback")
    assert all(a.status == "disabled" and a.status_detail == "non-loopback" for a in disabled)


def test_mcp_server_transport_fallback(tmp_path: Path) -> None:
    from acp.schema import AgentCapabilities, HttpMcpServer, McpCapabilities, McpServerStdio

    settings = Settings(storage_dir=tmp_path / "storage")
    manager = AcpSessionManager(settings=settings, mcp_base_url="http://127.0.0.1:7860/api/mcp/")

    http_caps = AgentCapabilities(mcp_capabilities=McpCapabilities(http=True))
    http_servers = manager._build_mcp_servers(http_caps, "tok-1")
    assert len(http_servers) == 1
    assert isinstance(http_servers[0], HttpMcpServer)

    stdio_caps = AgentCapabilities(mcp_capabilities=McpCapabilities(http=False))
    stdio_servers = manager._build_mcp_servers(stdio_caps, "tok-2")
    assert len(stdio_servers) == 1
    assert isinstance(stdio_servers[0], McpServerStdio)
    assert stdio_servers[0].args == ["-m", "agents.mcp_stdio_bridge", "--url", "http://127.0.0.1:7860/api/mcp/"]


@pytest.mark.asyncio
async def test_acp_session_manager_prompt_and_permission_roundtrip(tmp_path: Path) -> None:
    script_path = tmp_path / "mock_acp_agent.py"
    script_path.write_text(_MOCK_ACP_AGENT_SCRIPT, encoding="utf-8")

    registry = AgentRegistry(
        definitions=(
            AgentDefinition(
                id="mock",
                name="Mock Agent",
                description="Mock ACP agent for tests",
                candidates=(LaunchCandidate(binary=sys.executable, args=(str(script_path),)),),
            ),
        )
    )
    settings = Settings(storage_dir=tmp_path / "storage", log_dir=tmp_path / "logs")
    manager = AcpSessionManager(registry=registry, settings=settings, mcp_base_url="http://127.0.0.1:7860/api/mcp/")
    project_id = uuid4()

    session = await manager.create_session(project_id=project_id, agent_id="mock")
    try:
        assert session.agent_name == "MockACP"
        assert session.acp_session_id == "mock-sess-1"
        assert (session.cwd / "AGENTS.md").is_file()
        assert "$STUDIO_MCP_CLI" in (session.cwd / "AGENTS.md").read_text(encoding="utf-8")
        pi_mcp = (session.cwd / ".pi" / "mcp.json").read_text(encoding="utf-8")
        assert "${STUDIO_MCP_TOKEN}" in pi_mcp
        assert session.mcp_token not in pi_mcp
        assert manager.resolve_mcp_token(session.mcp_token) == StudioMcpContext(
            project_id=project_id,
            session_id=session.id,
        )

        # Dynamically switching project context updates both the session and its MCP token
        other_project_id = uuid4()
        manager.update_session_project(session, other_project_id)
        assert session.project_id == other_project_id
        assert manager.resolve_mcp_token(session.mcp_token) == StudioMcpContext(
            project_id=other_project_id,
            session_id=session.id,
        )
        manager.update_session_project(session, project_id)

        queue = session.subscribe()
        await manager.send_prompt(session, "check my robots")

        received_types: list[str] = []
        message_chunks: list[str] = []
        tool_progress_events: list[dict] = []

        while True:
            event = await asyncio.wait_for(queue.get(), timeout=10.0)
            received_types.append(event.type)
            if event.type == "permission_request":
                assert session.resolve_permission(event.data["request_id"], "allow") is True
            elif event.type == "tool_call_progress":
                tool_progress_events.append(event.data)
            elif event.type == "agent_message_chunk":
                message_chunks.append(event.data["text"])
            elif event.type == "turn_complete":
                break

        assert "tool_call_start" in received_types
        assert "tool_call_progress" in received_types
        assert "permission_request" in received_types
        assert tool_progress_events[0]["raw_output"] == {"ports": ["/dev/ttyACM0"]}
        assert tool_progress_events[0]["content"] == [
            {
                "type": "diff",
                "path": "config.yaml",
                "old_text": "port: /dev/ttyUSB0\n",
                "new_text": "port: /dev/ttyACM0\n",
            }
        ]
        assert "".join(message_chunks) == "Echo(allow): check my robots"

        # Model inspection & switching via config_options
        assert session.config_options[0].id == "model"
        assert session.config_options[0].current_value == "model-a"
        updated_opts = await manager.set_config_option(session, "model", "model-b")
        assert updated_opts[0].current_value == "model-b"

        # Listing and resuming previous sessions
        prev = await manager.list_previous_sessions(project_id=project_id, agent_id="mock")
        assert len(prev) == 1
        assert prev[0].session_id == "prev-sess-1"
        assert prev[0].title == "Camera debug"

        resumed = await manager.create_session(
            project_id=project_id,
            agent_id="mock",
            resume_session_id="prev-sess-1",
        )
        assert resumed.acp_session_id == "prev-sess-1"
        assert [e.type for e in resumed.history] == ["user_message_chunk", "agent_message_chunk"]
        assert resumed.history[0].data["text"] == "Previous question"
        assert resumed.history[1].data["text"] == "Previous answer"

        # Deleting a previous session
        await manager.delete_previous_session(project_id=project_id, acp_session_id="prev-sess-1", agent_id="mock")
        remaining = await manager.list_previous_sessions(project_id=project_id, agent_id="mock")
        assert remaining == []
    finally:
        await manager.shutdown()

    assert manager.resolve_mcp_token(session.mcp_token) is None
    assert manager.list_sessions(project_id) == []

    # Verify per-session shareable trace files were persisted under <STORAGE_DIR>/agents/<session_id>/
    import json

    session_log_dir = settings.storage_dir / "agents" / session.id
    meta_file = session_log_dir / "meta.json"
    events_file = session_log_dir / "events.jsonl"
    assert meta_file.is_file()
    assert events_file.is_file()
    meta_data = json.loads(meta_file.read_text(encoding="utf-8"))
    assert meta_data["id"] == session.id
    assert meta_data["status"] == "closed"
    assert "closed_at" in meta_data
    raw_events = events_file.read_text(encoding="utf-8")
    assert session.mcp_token not in raw_events
    event_types = [json.loads(line)["type"] for line in raw_events.splitlines() if line.strip()]
    assert {"user_prompt", "tool_call_start", "permission_request", "permission_response", "turn_complete"}.issubset(
        set(event_types)
    )


@pytest.mark.asyncio
async def test_studio_mcp_server_auth_and_tools(tmp_path: Path) -> None:
    settings = Settings(storage_dir=tmp_path / "storage")
    settings.log_dir.mkdir(parents=True, exist_ok=True)
    (settings.log_dir / "app.log").write_text("line 1\nline 2\nERROR camera busy\n", encoding="utf-8")
    mcp_server = create_studio_mcp_server(settings=settings)
    inner_app = mcp_server.streamable_http_app(
        streamable_http_path="/",
        stateless_http=True,
        json_response=True,
    )

    project_id = uuid4()
    valid_token = "test-secret-token"
    app = AuthenticatedMcpAsgiApp(
        inner_app,
        lambda token: StudioMcpContext(project_id=project_id, session_id="s1") if token == valid_token else None,
    )

    async with (
        mcp_server.session_manager.run(),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1:7860") as client,
    ):
        headers = {
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        }
        # Reject missing / invalid token
        unauth = await client.post("/", headers=headers, json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert unauth.status_code == 401

        auth_headers = {**headers, "Authorization": f"Bearer {valid_token}"}
        tools_resp = await client.post(
            "/",
            headers=auth_headers,
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
        )
        assert tools_resp.status_code == 200
        tool_names = {t["name"] for t in tools_resp.json()["result"]["tools"]}
        assert {
            "get_project_overview",
            "list_robot_catalog",
            "list_camera_catalog",
            "discover_cameras",
            "discover_serial_ports",
            "find_robot_calibrations",
            "diagnose_robot_connection",
            "diagnose_camera_connection",
            "diagnose_usb_connections",
            "collect_usb_inventory",
            "get_system_hardware",
            "get_live_sessions",
            "list_policies",
            "list_log_sources",
            "get_recent_logs",
            "get_openapi_spec",
            "call_studio_api",
            "create_robot",
            "create_camera",
            "create_environment",
            "update_robot",
            "update_camera",
            "update_environment",
            "list_datasets",
            "get_dataset_summary",
            "inspect_episode",
            "list_models",
            "get_training_metrics",
            "list_project_jobs",
            "find_documentation",
            "get_app_links",
        }.issubset(tool_names)

        logs_resp = await client.post(
            "/",
            headers=auth_headers,
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "get_recent_logs", "arguments": {"source": "application", "lines": 10}},
            },
        )
        assert logs_resp.status_code == 200
        body = logs_resp.json()["result"]
        assert "ERROR camera busy" in str(body)

        doctor_resp = await client.post(
            "/",
            headers=auth_headers,
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "diagnose_usb_connections", "arguments": {"tree": True}},
            },
        )
        assert doctor_resp.status_code == 200
        doctor_result = doctor_resp.json()["result"]["structuredContent"]
        assert doctor_result["supported"] is True
        assert "USB connection diagnostics" in doctor_result["rendered"]
        assert "findings" in doctor_result["report"]

        inv_resp = await client.post(
            "/",
            headers=auth_headers,
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "collect_usb_inventory", "arguments": {}},
            },
        )
        assert inv_resp.status_code == 200
        assert inv_resp.json()["result"]["structuredContent"]["supported"] is True

        hw_resp = await client.post(
            "/",
            headers=auth_headers,
            json={
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "get_system_hardware", "arguments": {}},
            },
        )
        assert hw_resp.status_code == 200
        hw_result = hw_resp.json()["result"]["structuredContent"]
        assert "inference_devices" in hw_result
        assert "training_devices" in hw_result
        assert "video_recording_presets" in hw_result
        assert hw_result["app_links"]["settings"] == "/settings"

        # Invalid create_environment payload returns structured error instead of opaque exception
        bad_env_resp = await client.post(
            "/",
            headers=auth_headers,
            json={
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "create_environment",
                    "arguments": {
                        "name": "Bad Env",
                        "robots": [{"robot_id": str(uuid4()), "tele_operator": False}],
                    },
                },
            },
        )
        assert bad_env_resp.status_code == 200
        bad_env = bad_env_resp.json()["result"]["structuredContent"]
        assert bad_env["ok"] is False
        assert bad_env["retryable"] is False
        assert "error" in bad_env
        assert "expected_schema" in bad_env

        # Verify mcp_cli helper works against the same authenticated MCP endpoint
        from agents.mcp_cli import call_mcp_tool, list_mcp_tools

        sync_client = httpx.Client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={"jsonrpc": "2.0", "id": 1, "result": {"tools": [{"name": "get_project_overview"}]}},
                )
            )
        )
        listed = list_mcp_tools("http://127.0.0.1:7860/api/mcp/", valid_token, client=sync_client)
        assert [t["name"] for t in listed] == ["get_project_overview"]
        call_result = call_mcp_tool(
            "http://127.0.0.1:7860/api/mcp/", valid_token, "get_project_overview", {}, client=sync_client
        )
        assert "tools" in call_result


@pytest.mark.asyncio
async def test_builtin_studio_assistant_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread

    call_count = 0

    class _MockOvmsHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            _ = (format, args)

        def do_GET(self) -> None:
            if self.path == "/v3/models":
                body = json.dumps({"data": [{"id": "OpenVINO/Qwen3-4B-int4-ov"}, {"id": "OpenVINO/Qwen3-8B-int4-ov"}]})
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body.encode("utf-8"))
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            nonlocal call_count
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))

            if self.path == "/api/mcp/":
                method = req.get("method")
                if method == "tools/list":
                    resp_obj = {
                        "jsonrpc": "2.0",
                        "id": req.get("id", 1),
                        "result": {
                            "tools": [
                                {
                                    "name": "discover_serial_ports",
                                    "description": "List serial ports",
                                    "inputSchema": {"type": "object", "properties": {}},
                                }
                            ]
                        },
                    }
                else:
                    resp_obj = {
                        "jsonrpc": "2.0",
                        "id": req.get("id", 2),
                        "result": {"structuredContent": {"ports": ["/dev/ttyACM0"]}},
                    }
            elif self.path == "/v3/chat/completions":
                call_count += 1
                if call_count == 1:
                    resp_obj = {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {"name": "discover_serial_ports", "arguments": "{}"},
                                        }
                                    ],
                                }
                            }
                        ]
                    }
                else:
                    model_name = req["model"]
                    sse_chunks = [
                        f"data: {json.dumps({'choices': [{'delta': {'content': 'Found /dev/ttyACM0 '}}]})}\n\n",
                        f"data: {json.dumps({'choices': [{'delta': {'content': f'using {model_name}.'}}]})}\n\n",
                        "data: [DONE]\n\n",
                    ]
                    body = "".join(sse_chunks).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(body)
                    return
            else:
                self.send_response(404)
                self.end_headers()
                return

            body = json.dumps(resp_obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    server = HTTPServer(("127.0.0.1", 0), _MockOvmsHandler)
    port = server.server_address[1]
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()

    from settings import AgentAssistantSettings, AgentSettings

    settings = Settings(
        storage_dir=tmp_path / "storage",
        agents=AgentSettings(
            enabled_agents=["studio-assistant"],
            assistant=AgentAssistantSettings(
                base_url=f"http://127.0.0.1:{port}/v3",
                model="OpenVINO/Qwen3-4B-int4-ov",
            ),
        ),
    )
    monkeypatch.setattr("agents.manager.get_settings", lambda: settings)

    manager = AcpSessionManager(settings=settings, mcp_base_url=f"http://127.0.0.1:{port}/api/mcp/")
    project_id = uuid4()

    try:
        session = await manager.create_session(project_id=project_id, agent_id="studio-assistant")
        assert session.agent_name == "Studio Assistant"
        assert session.config_options[0].current_value == "OpenVINO/Qwen3-4B-int4-ov"

        queue = session.subscribe()
        await manager.send_prompt(session, "Check serial ports")
        chunks: list[str] = []
        seen_tools: list[str] = []
        while True:
            event = await asyncio.wait_for(queue.get(), timeout=10.0)
            if event.type == "tool_call_start":
                seen_tools.append(event.data["name"])
            elif event.type == "agent_message_chunk":
                chunks.append(event.data["text"])
            elif event.type == "turn_complete":
                break

        assert seen_tools == ["discover_serial_ports"]
        assert "Found /dev/ttyACM0 using OpenVINO/Qwen3-4B-int4-ov." in "".join(chunks)

        prev = await manager.list_previous_sessions(project_id=project_id, agent_id="studio-assistant")
        assert len(prev) == 1
        assert prev[0].session_id == session.acp_session_id

        await manager.delete_previous_session(
            project_id=project_id,
            acp_session_id=session.acp_session_id,
            agent_id="studio-assistant",
        )
        assert await manager.list_previous_sessions(project_id=project_id, agent_id="studio-assistant") == []
    finally:
        await manager.shutdown()
        server.shutdown()


def test_dataset_and_model_analysis_helpers(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    from agents.mcp_tools_analysis import analyze_episode_parquet, summarize_metrics_csv

    # Build a tiny synthetic LeRobot parquet file with 2 episodes and a static streak in ep 0
    data_dir = tmp_path / "dataset" / "data" / "chunk-000"
    data_dir.mkdir(parents=True)
    table = pa.table(
        {
            "episode_index": [0, 0, 0, 0, 1],
            "observation.state": [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.5, 1.5], [2.0, 3.0]],
            "action": [[0.1, 1.1], [0.1, 1.1], [0.2, 1.2], [0.6, 1.6], [2.1, 3.1]],
        }
    )
    pq.write_table(table, data_dir / "episode_000000.parquet")

    ep0 = analyze_episode_parquet(tmp_path / "dataset", episode_index=0, fps=30.0)
    assert ep0["found"] is True
    assert ep0["frame_count"] == 4
    assert ep0["stats"]["observation.state"]["dims"] == 2
    assert ep0["stats"]["observation.state"]["max_static_frame_streak"] == 2
    assert ep0["stats"]["observation.state"]["non_finite_count"] == 0

    missing = analyze_episode_parquet(tmp_path / "dataset", episode_index=99, fps=30.0)
    assert missing["found"] is False

    # Build a synthetic Lightning metrics.csv
    metrics_csv = tmp_path / "metrics.csv"
    metrics_csv.write_text(
        "step,train_loss,val_loss\n0,1.5,1.6\n10,0.9,1.0\n20,0.4,0.5\n",
        encoding="utf-8",
    )
    summary = summarize_metrics_csv(metrics_csv, max_points=2)
    assert summary["exists"] is True
    assert summary["row_count"] == 3
    assert summary["summary"]["train_loss"]["first"] == 1.5
    assert summary["summary"]["train_loss"]["last"] == 0.4
    assert summary["summary"]["val_loss"]["min"] == 0.5
    assert len(summary["samples"]) == 2


def test_inline_qwen_think_and_tool_call_stream_parser() -> None:
    from agents.builtin_agent import _InlineTagStreamParser

    parser = _InlineTagStreamParser()
    # Feed split across awkward token boundaries
    chunks = [
        "<th",
        "ink>Let me check USB ",
        "ports.</thi",
        "nk>\n\n<tool_",
        'call> {"name": "diagnose_usb_connections", "arguments": {"selector": null, "tree": true}} </tool',
        "_call>Done!",
    ]
    events: list[tuple[str, str]] = []
    for c in chunks:
        events.extend(parser.feed(c))
    events.extend(parser.flush())

    thought = "".join(text for kind, text in events if kind == "thought")
    visible = "".join(text for kind, text in events if kind == "text").strip()
    assert thought == "Let me check USB ports."
    assert visible == "Done!"
    assert len(parser.parsed_tool_calls) == 1
    assert parser.parsed_tool_calls[0]["function"]["name"] == "diagnose_usb_connections"
    assert parser.parsed_tool_calls[0]["function"]["arguments"] == '{"selector": null, "tree": true}'


def test_find_documentation_search() -> None:
    from agents.mcp_tools_docs import search_documentation

    usb_res = search_documentation(query="usb permission troubleshooting")
    assert usb_res["wip"] is True
    assert usb_res["matches"][0]["path"] == "how-to/troubleshooting.md"

    ssh_res = search_documentation(query="ssh remote training", section="how-to")
    assert any(m["path"] == "how-to/remote-training/ssh.md" for m in ssh_res["matches"])

    dev_res = search_documentation(section="development")
    assert all(m["section"] == "development" for m in dev_res["matches"])

    from agents.mcp_tools_docs import build_app_links

    global_links = build_app_links(None)
    assert global_links["global"]["projects"] == "/projects"
    assert global_links["project"] is None

    proj_links = build_app_links("proj-123")
    assert proj_links["project"]["new_robot"] == "/projects/proj-123/robots/new"
    assert proj_links["project"]["so101_setup"] == "/projects/proj-123/robots/new/so101-setup"

    from agents.mcp_tools_docs import read_documentation_file

    # Resolves Diataxis path via legacy fallback and blocks path traversal
    doc = read_documentation_file("how-to/environments.md")
    assert doc is not None
    assert doc["path"] == "how-to/environments.md"
    assert len(doc["content"]) > 20
    assert read_documentation_file("../../etc/passwd") is None


def test_context_specific_system_prompts() -> None:
    from agents.prompts import build_studio_system_prompt, build_workspace_agents_md

    global_prompt = build_studio_system_prompt(has_project=False)
    project_prompt = build_studio_system_prompt(has_project=True)

    assert "No Project Selected" in global_prompt
    assert "create_project" in global_prompt
    assert "### Next steps" in global_prompt
    assert "```suggestions" in global_prompt
    assert "```studio-card" in global_prompt

    assert "Active Project" in project_prompt
    assert "diagnose_robot_connection" in project_prompt
    assert "find_robot_calibrations" in project_prompt
    assert "serial_number" in project_prompt
    assert "### Next steps" in project_prompt

    assert build_workspace_agents_md(has_project=False).startswith("# Physical AI Studio Workspace")
    assert build_workspace_agents_md(has_project=True).startswith("# Physical AI Studio Project Workspace")


def test_filter_openapi_spec() -> None:
    from agents.mcp_tools_openapi import filter_openapi_spec

    fake_spec = {
        "info": {"title": "Studio", "version": "0.3.0"},
        "paths": {
            "/api/projects/{project_id}/environments": {
                "post": {
                    "summary": "Create environment",
                    "requestBody": {"$ref": "#/components/schemas/Environment"},
                }
            },
            "/api/health": {"get": {"summary": "Health check"}},
        },
        "components": {
            "schemas": {
                "Environment": {"type": "object", "properties": {"name": {"type": "string"}}},
                "Unrelated": {"type": "object"},
            }
        },
    }

    overview = filter_openapi_spec(fake_spec)
    assert overview["path_count"] == 2
    assert "/api/health" in overview["paths_index"]

    filtered = filter_openapi_spec(fake_spec, path_filter="/environments")
    assert list(filtered["paths"].keys()) == ["/api/projects/{project_id}/environments"]
    assert "Environment" in filtered["schemas"]
    assert "Unrelated" not in filtered["schemas"]


def test_scan_lerobot_calibration_cache(tmp_path: Path) -> None:
    import json

    from agents.mcp_server import _scan_lerobot_calibration_cache

    so101_dir = tmp_path / "robots" / "so101_follower"
    so101_dir.mkdir(parents=True)
    cal = {"shoulder_pan": {"id": 1, "drive_mode": 0, "homing_offset": 135, "range_min": 732, "range_max": 3454}}
    (so101_dir / "my_follower.json").write_text(json.dumps(cal), encoding="utf-8")

    found = _scan_lerobot_calibration_cache(tmp_path, robot_type="so101_follower")
    assert len(found) == 1
    assert found[0]["source"] == "lerobot_cache"
    assert found[0]["robot_name"] == "my_follower"
    assert found[0]["calibration"]["shoulder_pan"]["homing_offset"] == 135
