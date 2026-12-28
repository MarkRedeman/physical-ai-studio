# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Per-session filesystem recorder storing shareable ACP transcripts under `<STORAGE_DIR>/agents/<session_id>/`."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from loguru import logger

if TYPE_CHECKING:
    from pathlib import Path


class AgentSessionRecorder:
    """Writes secret-free session metadata (`meta.json`) and event stream (`events.jsonl`)."""

    def __init__(self, base_dir: Path, session_id: str) -> None:
        safe_id = session_id.replace("/", "_").replace("\\", "_")
        self._dir = base_dir / "agents" / safe_id
        self._meta_path = self._dir / "meta.json"
        self._events_path = self._dir / "events.jsonl"
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.warning("Could not create agent session log directory {}: {}", self._dir, exc)

    @property
    def session_dir(self) -> Path:
        return self._dir

    def write_meta(self, meta: dict[str, Any]) -> None:
        """Persist or update `meta.json` for this session."""
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            self._meta_path.write_text(json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8")
        except OSError as exc:
            logger.warning("Could not write agent session metadata {}: {}", self._meta_path, exc)

    def record_event(self, event_type: str, data: dict[str, Any]) -> None:
        """Append a single timestamped event line to `events.jsonl`."""
        entry = {
            "ts": datetime.now(UTC).isoformat(),
            "type": event_type,
            "data": data,
        }
        try:
            self._dir.mkdir(parents=True, exist_ok=True)
            with self._events_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, default=str) + "\n")
        except OSError as exc:
            logger.warning("Could not append agent session event to {}: {}", self._events_path, exc)
