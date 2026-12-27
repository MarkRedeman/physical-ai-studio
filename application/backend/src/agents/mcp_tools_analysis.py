# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Read-only MCP tools for dataset and model analysis in Physical AI Studio."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import UUID

import numpy as np
import pyarrow.parquet as pq
import yaml

from db import get_async_db_session_ctx
from services.dataset_service import DatasetService
from services.job_service import JobService
from services.model_metrics_service import ModelMetricsService
from services.model_service import ModelService

if TYPE_CHECKING:
    from collections.abc import Callable

    from mcp.server.mcpserver import MCPServer

    from agents.mcp_server import StudioMcpContext


def _read_json_if_exists(path: Path) -> Any:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl_if_exists(path: Path, limit: int = 100) -> list[Any]:
    if not path.is_file():
        return []
    rows: list[Any] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            rows.append(json.loads(stripped))
            if len(rows) >= limit:
                break
    return rows


def _summarize_vector_series(values: list[Any]) -> dict[str, Any] | None:
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.size == 0 or arr.ndim == 0:
        return None
    if arr.ndim == 1:
        arr = arr[:, None]

    non_finite = int(np.size(arr) - np.sum(np.isfinite(arr)))
    finite_arr = np.where(np.isfinite(arr), arr, np.nan)

    max_static_streak = 0
    if arr.shape[0] > 1:
        diffs = np.nanmax(np.abs(np.diff(finite_arr, axis=0)), axis=1)
        streak = 0
        for d in diffs:
            if np.isfinite(d) and d < 1e-4:
                streak += 1
                max_static_streak = max(max_static_streak, streak)
            else:
                streak = 0

    return {
        "frames": int(arr.shape[0]),
        "dims": int(arr.shape[1]),
        "non_finite_count": non_finite,
        "max_static_frame_streak": max_static_streak,
        "min": [round(float(x), 4) if math.isfinite(x) else None for x in np.nanmin(finite_arr, axis=0)],
        "max": [round(float(x), 4) if math.isfinite(x) else None for x in np.nanmax(finite_arr, axis=0)],
        "mean": [round(float(x), 4) if math.isfinite(x) else None for x in np.nanmean(finite_arr, axis=0)],
        "std": [round(float(x), 4) if math.isfinite(x) else None for x in np.nanstd(finite_arr, axis=0)],
    }


def analyze_episode_parquet(dataset_root: Path, episode_index: int, fps: float | None = None) -> dict[str, Any]:
    """Compute frame count, duration, and per-joint/action statistics for an episode from LeRobot parquet files."""
    data_dir = dataset_root / "data"
    parquet_files = sorted(data_dir.rglob("*.parquet")) if data_dir.is_dir() else []
    if not parquet_files:
        return {"episode_index": episode_index, "found": False, "error": "No parquet data files found in dataset."}

    matched_rows: list[dict[str, Any]] = []
    for pf in parquet_files:
        table = pq.read_table(pf)
        if "episode_index" not in table.column_names:
            continue
        ep_col = table["episode_index"].to_pylist()
        indices = [idx for idx, val in enumerate(ep_col) if int(val) == episode_index]
        if not indices:
            continue
        subset = table.take(indices)
        matched_rows.extend(subset.to_pylist())

    if not matched_rows:
        return {"episode_index": episode_index, "found": False, "error": f"Episode {episode_index} not found."}

    frame_count = len(matched_rows)
    columns = list(matched_rows[0].keys())
    stats: dict[str, Any] = {}
    for col in ("observation.state", "action"):
        if col in columns:
            summary = _summarize_vector_series([row[col] for row in matched_rows])
            if summary is not None:
                stats[col] = summary

    return {
        "episode_index": episode_index,
        "found": True,
        "frame_count": frame_count,
        "duration_s": round(frame_count / fps, 3) if fps and fps > 0 else None,
        "columns": columns,
        "stats": stats,
    }


def summarize_metrics_csv(metrics_path: Path, max_points: int = 30) -> dict[str, Any]:
    """Read a Lightning metrics.csv file and return per-metric summaries plus downsampled curve points."""
    if not metrics_path.is_file():
        return {"exists": False, "path": str(metrics_path), "row_count": 0, "summary": {}, "samples": []}

    rows: list[dict[str, float | str]] = []
    numeric_series: dict[str, list[float]] = {}

    with metrics_path.open("r", encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh)
        for raw_row in reader:
            parsed: dict[str, float | str] = {}
            for key, raw_val in raw_row.items():
                if not key or raw_val is None or raw_val == "":
                    continue
                try:
                    num = float(raw_val)
                    if math.isfinite(num):
                        parsed[key] = num
                        numeric_series.setdefault(key, []).append(num)
                except ValueError:
                    parsed[key] = raw_val
            if parsed:
                rows.append(parsed)

    summary = {
        key: {
            "count": len(vals),
            "first": vals[0],
            "last": vals[-1],
            "min": min(vals),
            "max": max(vals),
        }
        for key, vals in numeric_series.items()
    }

    clamped = max(1, min(max_points, 200))
    if len(rows) <= clamped:
        samples = rows
    else:
        step = (len(rows) - 1) / (clamped - 1)
        samples = [rows[round(i * step)] for i in range(clamped)]

    return {
        "exists": True,
        "path": str(metrics_path),
        "row_count": len(rows),
        "summary": summary,
        "samples": samples,
    }


def _register_dataset_analysis_tools(
    mcp: MCPServer,
    *,
    require_ctx: Callable[[], StudioMcpContext],
) -> None:
    @mcp.tool()
    async def list_datasets() -> list[dict[str, Any]]:
        """List all datasets belonging to the active project."""
        ctx = require_ctx()
        async with get_async_db_session_ctx() as db:
            datasets = await DatasetService(db).get_dataset_list()
        return [d.model_dump(mode="json") for d in datasets if d.project_id == ctx.project_id]

    @mcp.tool()
    async def get_dataset_summary(dataset_id: str) -> dict[str, Any]:
        """Return metadata, episode/frame counts, FPS, features, and tasks for a dataset."""
        ctx = require_ctx()
        did = UUID(dataset_id)
        async with get_async_db_session_ctx() as db:
            dataset = await DatasetService(db).get_dataset_by_id(did)
        if dataset.project_id != ctx.project_id:
            raise ValueError(f"Dataset '{dataset_id}' does not belong to the active project.")

        root = Path(dataset.path).expanduser()
        info = _read_json_if_exists(root / "meta" / "info.json")
        tasks = _read_jsonl_if_exists(root / "meta" / "tasks.jsonl")
        return {
            "dataset": dataset.model_dump(mode="json"),
            "path_exists": root.is_dir(),
            "info": info,
            "tasks": tasks,
        }

    @mcp.tool()
    async def inspect_episode(dataset_id: str, episode_index: int) -> dict[str, Any]:
        """Inspect an episode's frame count, duration, state/action statistics, NaNs, and static-frame streaks."""
        ctx = require_ctx()
        did = UUID(dataset_id)
        async with get_async_db_session_ctx() as db:
            dataset = await DatasetService(db).get_dataset_by_id(did)
        if dataset.project_id != ctx.project_id:
            raise ValueError(f"Dataset '{dataset_id}' does not belong to the active project.")

        root = Path(dataset.path).expanduser()
        info = _read_json_if_exists(root / "meta" / "info.json") or {}
        fps = info.get("fps") if isinstance(info, dict) else None
        return analyze_episode_parquet(root, episode_index, fps=float(fps) if fps else None)


def _register_model_analysis_tools(
    mcp: MCPServer,
    *,
    require_ctx: Callable[[], StudioMcpContext],
) -> None:
    @mcp.tool()
    async def list_models() -> list[dict[str, Any]]:
        """List all trained/imported models in the active project."""
        ctx = require_ctx()
        async with get_async_db_session_ctx() as db:
            models = await ModelService(db).get_model_list()
        project_models = [m for m in models if m.project_id == ctx.project_id]
        results: list[dict[str, Any]] = []
        for model in project_models:
            metrics_path = await ModelMetricsService.get_model_metrics_path(model)
            results.append(
                {
                    **model.model_dump(mode="json"),
                    "has_metrics": metrics_path.is_file(),
                }
            )
        return results

    @mcp.tool()
    async def get_training_metrics(model_id: str, max_points: int = 30) -> dict[str, Any]:
        """Summarize training metrics (loss, lr, etc.) and hyperparameters for a model to guide improvements."""
        ctx = require_ctx()
        mid = UUID(model_id)
        async with get_async_db_session_ctx() as db:
            model = await ModelService(db).get_model_by_id(mid)
        if model.project_id != ctx.project_id:
            raise ValueError(f"Model '{model_id}' does not belong to the active project.")

        metrics_path = await ModelMetricsService.get_model_metrics_path(model)
        metrics = summarize_metrics_csv(metrics_path, max_points=max_points)

        hparams: Any = None
        for candidate in (
            Path(model.path).expanduser() / "version_0" / "hparams.yaml",
            Path(model.path).expanduser() / "config.yaml",
        ):
            if candidate.is_file():
                hparams = yaml.safe_load(candidate.read_text(encoding="utf-8"))
                break

        return {
            "model": model.model_dump(mode="json"),
            "metrics": metrics,
            "hparams": hparams,
        }

    @mcp.tool()
    async def list_project_jobs(limit: int = 20) -> list[dict[str, Any]]:
        """List recent training, export, and import jobs for the active project with status and error messages."""
        ctx = require_ctx()
        clamped = max(1, min(limit, 100))
        async with get_async_db_session_ctx() as db:
            jobs = await JobService(db).get_job_list(extra_filters={"project_id": str(ctx.project_id)})
        return [job.model_dump(mode="json") for job in jobs[:clamped]]


def register_analysis_tools(
    mcp: MCPServer,
    *,
    require_ctx: Callable[[], StudioMcpContext],
) -> None:
    """Register all read-only dataset, model, and job analysis tools on *mcp*."""
    _register_dataset_analysis_tools(mcp, require_ctx=require_ctx)
    _register_model_analysis_tools(mcp, require_ctx=require_ctx)
