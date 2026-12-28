# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WIP MCP tool for directing users to Physical AI Studio documentation.

Structured around the Diataxis layout introduced in physical-ai-studio#1663
(`application/docs/`). Update `DOCS_BASE_URL` once published docs URLs are finalized.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

    from mcp.server.mcpserver import MCPServer

    from agents.mcp_server import StudioMcpContext

DOCS_BASE_URL = "https://github.com/open-edge-platform/physical-ai-studio/blob/main/application/docs"
_FRONTMATTER_RE = re.compile(r"^---\s*\n.*?\n---\s*\n", re.DOTALL)

# Maps PR #1663 Diataxis paths to the pre-refactor filenames currently on disk so local doc cards
# render immediately before #1663 merges, and seamlessly use the new paths once merged.
_LEGACY_DOC_FALLBACK: dict[str, str] = {
    "getting-started/installation.md": "01-installation.md",
    "how-to/updating.md": "02-update-existing-installation.md",
    "getting-started/quickstart.md": "03-getting-started.md",
    "how-to/environments.md": "04-environment-setup.md",
    "how-to/datasets.md": "05-recording-datasets.md",
    "how-to/training.md": "06-training-policies.md",
    "how-to/remote-training/README.md": "07-remote-training.md",
    "how-to/deployment.md": "08-deploying-model-policies.md",
    "how-to/virtual-usb-ports.md": "09-virtual-usb-ports.md",
    "development/robot-plugins.md": "robot-plugins.md",
    "reference/robot-plugins.md": "robot-plugins.md",
}


def get_local_docs_root() -> Path:
    """Return the local `application/docs` directory relative to the backend source tree."""
    return Path(__file__).resolve().parents[3] / "docs"


def resolve_local_doc_file(doc_path: str, *, docs_root: Path | None = None) -> Path | None:
    """Safely resolve a relative Markdown path under `application/docs/`, falling back to legacy filenames."""
    cleaned = doc_path.strip().lstrip("/")
    if not cleaned or ".." in cleaned or not cleaned.endswith(".md"):
        return None

    root = (docs_root or get_local_docs_root()).resolve()
    if not root.is_dir():
        return None

    candidates = [cleaned]
    if cleaned in _LEGACY_DOC_FALLBACK:
        candidates.append(_LEGACY_DOC_FALLBACK[cleaned])

    for rel in candidates:
        candidate = (root / rel).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            continue
        if candidate.is_file():
            return candidate
    return None


def read_documentation_file(doc_path: str, *, docs_root: Path | None = None) -> dict[str, Any] | None:
    """Read a local documentation Markdown file and return its title, body, and external URL."""
    file_path = resolve_local_doc_file(doc_path, docs_root=docs_root)
    if file_path is None:
        return None

    raw = file_path.read_text(encoding="utf-8", errors="replace")
    body = _FRONTMATTER_RE.sub("", raw, count=1).strip()

    catalog_entry = next((e for e in DOCS_CATALOG if e.path == doc_path.strip().lstrip("/")), None)
    title = catalog_entry.title if catalog_entry else file_path.stem.replace("-", " ").title()
    for line in body.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
            break

    return {
        "path": doc_path.strip().lstrip("/"),
        "title": title,
        "content": body,
        "url": f"{DOCS_BASE_URL}/{doc_path.strip().lstrip('/')}",
    }


@dataclass(frozen=True, slots=True)
class DocEntry:
    """One documentation page in Studio's Diataxis documentation tree."""

    path: str
    section: str
    title: str
    summary: str
    keywords: tuple[str, ...]

    @property
    def url(self) -> str:
        return f"{DOCS_BASE_URL}/{self.path}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "section": self.section,
            "path": self.path,
            "url": self.url,
            "summary": self.summary,
        }


# Mirrors the Diataxis structure of open-edge-platform/physical-ai-studio#1663.
DOCS_CATALOG: tuple[DocEntry, ...] = (
    DocEntry(
        path="index.md",
        section="overview",
        title="Physical AI Studio Documentation",
        summary="Entry point and task routing for Physical AI Studio documentation.",
        keywords=("home", "index", "overview", "docs", "start"),
    ),
    # Getting started
    DocEntry(
        path="getting-started/installation.md",
        section="getting-started",
        title="Installation",
        summary="Install Physical AI Studio locally (CPU, CUDA, XPU) or with Docker.",
        keywords=("install", "setup", "docker", "xpu", "cuda", "cpu", "uv"),
    ),
    DocEntry(
        path="getting-started/quickstart.md",
        section="getting-started",
        title="Quickstart",
        summary="First end-to-end run in Physical AI Studio.",
        keywords=("quickstart", "first", "tutorial", "getting started"),
    ),
    DocEntry(
        path="getting-started/studio-workflow.md",
        section="getting-started",
        title="Studio Workflow",
        summary="Overview of the collect -> train -> evaluate -> deploy workflow in Studio.",
        keywords=("workflow", "pipeline", "collect", "train", "deploy"),
    ),
    DocEntry(
        path="getting-started/studio-to-runtime.md",
        section="getting-started",
        title="From Studio to Runtime",
        summary="Export policies from Studio and run them with PhysicalAI Runtime.",
        keywords=("runtime", "export", "deploy", "inference", "physicalai"),
    ),
    # How-to guides
    DocEntry(
        path="how-to/environments.md",
        section="how-to",
        title="Configure Robots, Cameras, and Environments",
        summary="Add robots, cameras, and wire them together into recording/inference environments.",
        keywords=("robot", "camera", "environment", "setup", "add", "teleop", "leader", "follower"),
    ),
    DocEntry(
        path="how-to/datasets.md",
        section="how-to",
        title="Record and Manage Datasets",
        summary="Record episodes, inspect datasets, import/export LeRobot datasets, and use Rerun.",
        keywords=("dataset", "record", "episode", "lerobot", "rerun", "import", "video"),
    ),
    DocEntry(
        path="how-to/training.md",
        section="how-to",
        title="Train Policies",
        summary="Configure and launch policy training jobs, monitor metrics, and tune hyperparameters.",
        keywords=("train", "training", "policy", "model", "metrics", "loss", "int8", "quantization"),
    ),
    DocEntry(
        path="how-to/deployment.md",
        section="how-to",
        title="Deploy Trained Models",
        summary="Export models (ONNX, OpenVINO, Torch, ExecuTorch) and run inference on robots.",
        keywords=("deploy", "deployment", "export", "onnx", "openvino", "executorch", "inference"),
    ),
    DocEntry(
        path="how-to/plugins.md",
        section="how-to",
        title="Manage Robot and Camera Plugins",
        summary="Install, enable, and troubleshoot Studio robot and camera plugins.",
        keywords=("plugin", "plugins", "install", "robot plugin", "camera plugin"),
    ),
    DocEntry(
        path="how-to/simulation.md",
        section="how-to",
        title="Run MuJoCo Simulations",
        summary="Use physicalai-mujoco-plugin with Studio for simulated robots, cameras, and autopilot recording.",
        keywords=("simulation", "mujoco", "sim", "viser", "autopilot", "digital twin"),
    ),
    DocEntry(
        path="how-to/troubleshooting.md",
        section="how-to",
        title="Troubleshooting",
        summary="Diagnose common robot, camera, USB permission, and training issues.",
        keywords=("troubleshoot", "debug", "error", "offline", "usb", "permission", "dialout", "connection", "doctor"),
    ),
    DocEntry(
        path="how-to/virtual-usb-ports.md",
        section="how-to",
        title="Virtual USB Ports",
        summary="Create virtual serial ports (socat/PTY) for testing serial robot setups.",
        keywords=("virtual", "usb", "serial", "tty", "socat", "pty"),
    ),
    DocEntry(
        path="how-to/backup.md",
        section="how-to",
        title="Backup and Restore",
        summary="Back up and restore Studio projects, datasets, models, and settings.",
        keywords=("backup", "restore", "storage", "migrate"),
    ),
    DocEntry(
        path="how-to/updating.md",
        section="how-to",
        title="Updating Studio",
        summary="Upgrade an existing Physical AI Studio installation.",
        keywords=("update", "upgrade", "version"),
    ),
    DocEntry(
        path="how-to/remote-training/README.md",
        section="how-to",
        title="Remote Training Overview",
        summary="Train policies on remote GPU hosts via SSH, AWS, or Modal.",
        keywords=("remote", "training", "gpu", "cloud", "target"),
    ),
    DocEntry(
        path="how-to/remote-training/ssh.md",
        section="how-to",
        title="Remote Training over SSH",
        summary="Provision and train on a remote Linux GPU workstation over SSH.",
        keywords=("ssh", "remote", "trainer", "tunnel"),
    ),
    DocEntry(
        path="how-to/remote-training/aws-batch.md",
        section="how-to",
        title="Remote Training on AWS Batch",
        summary="Run managed Studio training jobs on AWS Batch.",
        keywords=("aws", "batch", "cloud", "remote", "training"),
    ),
    DocEntry(
        path="how-to/remote-training/aws-ec2.md",
        section="how-to",
        title="Remote Training on AWS EC2",
        summary="Configure an AWS EC2 GPU instance as a remote trainer.",
        keywords=("aws", "ec2", "gpu", "remote"),
    ),
    DocEntry(
        path="how-to/remote-training/modal.md",
        section="how-to",
        title="Remote Training on Modal",
        summary="Run serverless GPU training jobs on Modal.",
        keywords=("modal", "serverless", "gpu", "remote"),
    ),
    DocEntry(
        path="how-to/remote-training/security.md",
        section="how-to",
        title="Remote Training Security",
        summary="Security boundaries, loopback enforcement, and credential handling for remote trainers.",
        keywords=("security", "loopback", "ssh", "credentials", "trust"),
    ),
    # Explanation
    DocEntry(
        path="explanation/physical-ai.md",
        section="explanation",
        title="Physical AI Concepts",
        summary="Core concepts behind imitation learning, policies, observations, and actions.",
        keywords=("concept", "physical ai", "policy", "imitation learning", "vla"),
    ),
    DocEntry(
        path="explanation/starting-points.md",
        section="explanation",
        title="Choosing a Starting Point",
        summary="How to choose between real hardware, simulation, and public datasets.",
        keywords=("starting", "choose", "hardware", "simulation", "dataset"),
    ),
    DocEntry(
        path="explanation/storage.md",
        section="explanation",
        title="Storage and Data Layout",
        summary="Where Studio stores SQLite databases, datasets, models, logs, and settings.",
        keywords=("storage", "data", "directory", "settings", "sqlite", "logs"),
    ),
    DocEntry(
        path="explanation/architecture.md",
        section="explanation",
        title="Studio Architecture",
        summary="Internal architecture of Studio's backend, workers, and frontend.",
        keywords=("architecture", "backend", "frontend", "workers"),
    ),
    DocEntry(
        path="explanation/robot-plugin-architecture.md",
        section="explanation",
        title="Robot Plugin Architecture",
        summary="How external robot plugins integrate with Studio's catalog and transport.",
        keywords=("robot", "plugin", "architecture", "catalog"),
    ),
    DocEntry(
        path="explanation/runtime-session-architecture.md",
        section="explanation",
        title="Runtime Session Architecture",
        summary="How live teleoperation, recording, and inference sessions coordinate workers.",
        keywords=("runtime", "session", "architecture", "teleop", "recording"),
    ),
    # Reference
    DocEntry(
        path="reference/commands.md",
        section="reference",
        title="CLI Commands Reference",
        summary="Reference for `physicalai-studio` and `physicalai-studio hf` CLI commands.",
        keywords=("cli", "command", "commands", "hf", "huggingface"),
    ),
    DocEntry(
        path="reference/robot-plugins.md",
        section="reference",
        title="Robot Plugins Reference",
        summary="Supported robot plugins, payload schemas, and connection details.",
        keywords=("robot", "plugins", "so101", "trossen", "rebot", "reference"),
    ),
    DocEntry(
        path="reference/camera-plugins.md",
        section="reference",
        title="Camera Plugins Reference",
        summary="Supported camera drivers (USB, RealSense, Basler, IP camera, simulation).",
        keywords=("camera", "plugins", "usb", "realsense", "basler", "ipcam", "reference"),
    ),
    DocEntry(
        path="reference/policies.md",
        section="reference",
        title="Policies Reference",
        summary="Supported policy families, requirements, and export backend compatibility.",
        keywords=("policy", "policies", "act", "diffusion", "smolvla", "pi05", "reference"),
    ),
    DocEntry(
        path="reference/training-backends/README.md",
        section="reference",
        title="Training Backends Reference",
        summary="Contracts and configuration reference for local, remote, SSH, AWS, and Modal backends.",
        keywords=("training", "backend", "backends", "local", "remote", "aws", "modal"),
    ),
    # Development
    DocEntry(
        path="development/contributing.md",
        section="development",
        title="Contributing to Studio",
        summary="Development setup and contribution guidelines for Physical AI Studio.",
        keywords=("contributing", "develop", "setup", "pr"),
    ),
    DocEntry(
        path="development/robot-plugins.md",
        section="development",
        title="Developing Robot Plugins",
        summary="Build and register custom robot plugins for Physical AI Studio.",
        keywords=("develop", "robot", "plugin", "sdk", "custom"),
    ),
    DocEntry(
        path="development/camera-plugins.md",
        section="development",
        title="Developing Camera Plugins",
        summary="Build and register custom camera plugins for Physical AI Studio.",
        keywords=("develop", "camera", "plugin", "sdk", "custom"),
    ),
    DocEntry(
        path="development/testing-and-standards.md",
        section="development",
        title="Testing and Coding Standards",
        summary="Unit tests, linting, type-checking, and coding standards for Studio.",
        keywords=("test", "testing", "lint", "standards", "prek"),
    ),
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def search_documentation(
    query: str | None = None,
    section: str | None = None,
    limit: int = 8,
) -> dict[str, Any]:
    """Search Studio's Diataxis documentation catalog by keywords and/or section."""
    clamped_limit = max(1, min(limit, 20))
    candidates = [
        entry for entry in DOCS_CATALOG if section is None or entry.section == section.strip().lower()
    ]

    if not query or not query.strip():
        return {
            "wip": True,
            "note": "Documentation links follow the Diataxis layout from physical-ai-studio#1663.",
            "sections": ["getting-started", "how-to", "explanation", "reference", "development"],
            "matches": [entry.to_dict() for entry in candidates[:clamped_limit]],
        }

    tokens = _TOKEN_RE.findall(query.lower())
    scored: list[tuple[int, DocEntry]] = []
    for entry in candidates:
        haystack_title = entry.title.lower()
        haystack_summary = entry.summary.lower()
        haystack_path = entry.path.lower()
        score = 0
        for tok in tokens:
            if tok in entry.keywords:
                score += 4
            if tok in haystack_title:
                score += 3
            if tok in haystack_path:
                score += 2
            if tok in haystack_summary:
                score += 1
        if score > 0:
            scored.append((score, entry))

    scored.sort(key=lambda pair: (-pair[0], pair[1].path))
    matches = [entry.to_dict() for _, entry in scored[:clamped_limit]]
    if not matches:
        matches = [DOCS_CATALOG[0].to_dict()]

    return {
        "wip": True,
        "note": "Documentation links follow the Diataxis layout from physical-ai-studio#1663.",
        "query": query,
        "matches": matches,
    }


def build_app_links(project_id: str | None = None) -> dict[str, Any]:
    """Return in-app React Router paths mirroring `application/ui/src/paths.ts`."""
    global_links = {
        "projects": "/projects",
        "settings": "/settings",
        "training_targets": "/settings/training-targets",
        "hotkeys": "/settings/hotkeys",
        "plugins": "/plugins",
    }
    if not project_id:
        return {
            "global": global_links,
            "project": None,
            "note": (
                "Render any returned path as a Markdown link such as [Settings](/settings). "
                "Pass project_id (or open a project) to get project-specific routes."
            ),
        }

    base = f"/projects/{project_id}"
    return {
        "global": global_links,
        "project": {
            "project_id": project_id,
            "overview": base,
            "robots": f"{base}/robots",
            "new_robot": f"{base}/robots/new",
            "so101_setup": f"{base}/robots/new/so101-setup",
            "rebot_rs_setup": f"{base}/robots/new/rebot-rs-setup",
            "stararm_setup": f"{base}/robots/new/stararm-setup",
            "zero_calibration": f"{base}/robots/new/zero-calibration",
            "robot_detail_template": f"{base}/robots/{{robot_id}}",
            "robot_edit_template": f"{base}/robots/{{robot_id}}/edit",
            "cameras": f"{base}/cameras",
            "new_camera": f"{base}/cameras/new",
            "camera_detail_template": f"{base}/cameras/{{camera_id}}",
            "camera_edit_template": f"{base}/cameras/{{camera_id}}/edit",
            "environments": f"{base}/environments",
            "new_environment": f"{base}/environments/new",
            "environment_detail_template": f"{base}/environments/{{environment_id}}",
            "environment_edit_template": f"{base}/environments/{{environment_id}}/edit",
            "datasets": f"{base}/datasets",
            "dataset_detail_template": f"{base}/datasets/{{dataset_id}}",
            "dataset_record_template": f"{base}/datasets/{{dataset_id}}/record",
            "models": f"{base}/models",
        },
        "note": (
            "Render any returned path as a Markdown link such as "
            f"[Add a robot]({base}/robots/new) so the UI navigates in-app."
        ),
    }


def register_docs_tools(
    mcp: MCPServer,
    *,
    require_ctx: Callable[[], StudioMcpContext] | None = None,
) -> None:
    """Register WIP documentation lookup and in-app link tools on *mcp*."""

    @mcp.tool()
    async def find_documentation(
        query: str | None = None,
        section: str | None = None,
        limit: int = 8,
    ) -> dict[str, Any]:
        """Find relevant Physical AI Studio documentation pages and links (WIP, based on Diataxis layout).

        Args:
            query: Topic or question keywords (e.g. 'usb troubleshooting', 'remote training ssh', 'camera plugins').
            section: Optional Diataxis section filter: getting-started, how-to, explanation, reference, development.
            limit: Maximum number of documentation links to return (1-20).
        """
        return search_documentation(query=query, section=section, limit=limit)

    @mcp.tool()
    async def get_app_links(project_id: str | None = None) -> dict[str, Any]:
        """Return valid in-app Physical AI Studio UI routes so you can link users directly to pages and setup wizards.

        Args:
            project_id: Optional project UUID. Defaults to the active session's project if inside a project.
        """
        resolved_pid = project_id
        if resolved_pid is None and require_ctx is not None:
            ctx = require_ctx()
            if ctx.project_id is not None:
                resolved_pid = str(ctx.project_id)
        return build_app_links(resolved_pid)
