"""Read a project thumbnail directly from a LeRobot v3 dataset's video metadata."""

import json
from functools import lru_cache
from math import isfinite
from pathlib import Path

from loguru import logger


def get_project_thumbnail_png(root: Path, width: int, height: int) -> tuple[bytes, Path, int] | None:
    """Return a PNG from the first episode and camera, with its source and episode index."""
    info_path = root / "meta/info.json"
    if not info_path.is_file():
        return None

    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
        template = info.get("video_path")
        video_key = next((key for key, feature in info["features"].items() if feature["dtype"] == "video"), None)
        if not template or video_key is None:
            return None
        episode = _first_episode(root, video_key)
        if episode is None:
            return None

        prefix = f"videos/{video_key}/"
        video_path = (
            root
            / template.format(
                video_key=video_key,
                chunk_index=episode[f"{prefix}chunk_index"],
                file_index=episode[f"{prefix}file_index"],
            )
        ).resolve()
        if not video_path.is_relative_to(root.resolve()) or not video_path.is_file():
            return None

        stat = video_path.stat()
        render = _cached_thumbnail if width <= 320 and height <= 240 else _render_thumbnail
        png = render(video_path, episode[f"{prefix}from_timestamp"], width, height, stat.st_mtime_ns, stat.st_size)
        return png, video_path, episode["episode_index"]
    except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        logger.warning("Could not build project thumbnail for '{}': {}", root, error)
        return None


def _first_episode(root: Path, video_key: str) -> dict | None:
    from pyarrow.parquet import ParquetFile

    columns = [
        "episode_index",
        *(f"videos/{video_key}/{key}" for key in ("chunk_index", "file_index", "from_timestamp")),
    ]
    for path in sorted((root / "meta/episodes").glob("chunk-*/*.parquet")):
        with ParquetFile(path) as shard:
            batch = next(shard.iter_batches(batch_size=1, columns=columns), None)
        if batch is not None:
            return batch.to_pylist()[0]
    return None


def _render_thumbnail(path: Path, timestamp: float, width: int, height: int, _mtime: int, _size: int) -> bytes:
    import av

    if not isfinite(timestamp) or timestamp < 0:
        raise ValueError("Invalid episode timestamp")

    with av.open(str(path)) as container:
        stream = next(iter(container.streams.video), None)
        if stream is None or stream.time_base is None:
            raise ValueError("File has no video stream")
        container.seek(round(timestamp / stream.time_base), stream=stream)
        chosen = None
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            if frame.time > timestamp + 1e-4 and chosen is not None:
                break
            chosen = frame
            if frame.time >= timestamp - 1e-4:
                break
        if chosen is None:
            raise ValueError("No frame at the episode timestamp")

        encoder = av.CodecContext.create("png", "w")
        encoder.width, encoder.height, encoder.pix_fmt = width, height, "rgb24"
        rgb = chosen.reformat(width=width, height=height, format="rgb24")
        return b"".join(bytes(packet) for packet in [*encoder.encode(rgb), *encoder.encode(None)])


_cached_thumbnail = lru_cache(maxsize=128)(_render_thumbnail)
