from pathlib import Path

from internal_datasets.lerobot.project_thumbnail import get_project_thumbnail_png
from schemas import Project

from .episode_thumbnail_service import EpisodeThumbnail, EpisodeThumbnailService


class ProjectThumbnailService:
    def __init__(self, episode_thumbnail_service: EpisodeThumbnailService) -> None:
        self._episode_thumbnail_service = episode_thumbnail_service

    def get_thumbnail(self, project: Project, width: int = 320, height: int = 240) -> EpisodeThumbnail | None:
        if len(project.datasets) == 0:
            return None

        dataset = project.datasets[0]
        result = get_project_thumbnail_png(Path(dataset.path), width, height)
        if result is None:
            return None

        png, video_path, episode_index = result
        return self._episode_thumbnail_service.from_video(png, video_path, dataset.id, episode_index, width, height)
