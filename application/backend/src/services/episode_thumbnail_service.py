import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import format_datetime
from pathlib import Path
from uuid import UUID

from internal_datasets.dataset_client import DatasetClient


@dataclass(frozen=True)
class EpisodeThumbnail:
    content: bytes
    etag: str
    last_modified: str


class EpisodeThumbnailService:
    def get_thumbnail(
        self,
        dataset_id: UUID,
        dataset: DatasetClient,
        episode_index: int,
        camera: str | None = None,
        width: int = 320,
        height: int = 240,
    ) -> EpisodeThumbnail | None:
        video_key = self._resolve_video_key(dataset, camera)
        if video_key is None:
            return None

        result = dataset.get_episode_thumbnail_png(episode_index, video_key, width, height)
        if result is None:
            return None

        thumbnail_bytes, video_path = result
        return self.from_video(
            thumbnail_bytes, video_path, dataset_id, episode_index, width, height, video_key=video_key
        )

    @staticmethod
    def from_video(
        thumbnail_bytes: bytes,
        video_path: Path,
        dataset_id: UUID,
        episode_index: int,
        width: int,
        height: int,
        *,
        video_key: str | None = None,
    ) -> EpisodeThumbnail:
        """Build HTTP cache metadata from the source video version and thumbnail size."""
        video_stat = video_path.stat()
        source = video_path if video_key is None else video_key
        etag_payload = (
            f"{dataset_id}:{episode_index}:{source}:{width}x{height}:{video_stat.st_mtime_ns}:{video_stat.st_size}"
        )
        etag = hashlib.sha256(etag_payload.encode()).hexdigest()
        last_modified = format_datetime(datetime.fromtimestamp(video_stat.st_mtime, tz=UTC), usegmt=True)
        return EpisodeThumbnail(content=thumbnail_bytes, etag=f'"{etag}"', last_modified=last_modified)

    def _resolve_video_key(self, dataset: DatasetClient, camera: str | None) -> str | None:
        video_keys = dataset.get_video_keys()
        if len(video_keys) == 0:
            return None

        if camera is None:
            return video_keys[0]

        if camera in video_keys:
            return camera

        prefixed_camera = f"observation.images.{camera}"
        if prefixed_camera in video_keys:
            return prefixed_camera

        return None
