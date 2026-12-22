import base64
import json
from pathlib import Path
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from internal_datasets.lerobot.project_thumbnail import get_project_thumbnail_png
from schemas import Dataset, Project
from services.episode_thumbnail_service import EpisodeThumbnail
from services.project_thumbnail_service import ProjectThumbnailService


def _make_dataset() -> Dataset:
    return Dataset(
        id=uuid4(),
        name="Dataset 1",
        default_task="Task",
        project_id=uuid4(),
    )


def _make_project(datasets: list[Dataset]) -> Project:
    return Project(id=uuid4(), name="Project", datasets=datasets)


def test_get_thumbnail_returns_none_without_datasets() -> None:
    episode_thumbnail_service = MagicMock()
    service = ProjectThumbnailService(episode_thumbnail_service=episode_thumbnail_service)

    thumbnail = service.get_thumbnail(project=_make_project([]), width=320, height=240)

    assert thumbnail is None
    episode_thumbnail_service.from_video.assert_not_called()


def test_get_thumbnail_returns_none_without_episodes(monkeypatch: pytest.MonkeyPatch) -> None:
    episode_thumbnail_service = MagicMock()
    service = ProjectThumbnailService(episode_thumbnail_service=episode_thumbnail_service)
    monkeypatch.setattr("services.project_thumbnail_service.get_project_thumbnail_png", lambda *_: None)

    thumbnail = service.get_thumbnail(project=_make_project([_make_dataset()]), width=320, height=240)

    assert thumbnail is None
    episode_thumbnail_service.from_video.assert_not_called()


def test_get_thumbnail_delegates_to_episode_thumbnail_service(monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = _make_dataset()
    project = _make_project([dataset])
    video_path = Path("chunk.mp4")
    monkeypatch.setattr(
        "services.project_thumbnail_service.get_project_thumbnail_png", lambda *_: (b"png", video_path, 3)
    )

    expected = EpisodeThumbnail(
        content=b"png",
        etag='"etag"',
        last_modified="Wed, 06 Jan 2026 10:00:00 GMT",
    )
    episode_thumbnail_service = MagicMock()
    episode_thumbnail_service.from_video.return_value = expected
    service = ProjectThumbnailService(episode_thumbnail_service=episode_thumbnail_service)

    thumbnail = service.get_thumbnail(project=project, width=156, height=156)

    assert thumbnail == expected
    episode_thumbnail_service.from_video.assert_called_once_with(b"png", video_path, dataset.id, 3, 156, 156)


def test_project_thumbnail_decodes_av1_at_episode_offset(tmp_path: Path) -> None:
    from io import BytesIO

    import av
    import pyarrow as pa
    from pyarrow.parquet import write_table

    fixture = Path(__file__).parents[1] / "internal_datasets/fixtures/thumbnail_av1.mp4.base64"
    (tmp_path / "chunk-000-file-001.mp4").write_bytes(base64.b64decode(fixture.read_bytes()))
    shards = tmp_path / "meta/episodes/chunk-000"
    shards.mkdir(parents=True)
    video_key = "observation.images.main"
    (tmp_path / "meta/info.json").write_text(
        json.dumps(
            {
                "features": {video_key: {"dtype": "video"}},
                "video_path": "chunk-{chunk_index:03d}-file-{file_index:03d}.mp4",
            }
        )
    )
    write_table(
        pa.table(
            {
                "episode_index": [3],
                f"videos/{video_key}/chunk_index": [0],
                f"videos/{video_key}/file_index": [1],
                f"videos/{video_key}/from_timestamp": [0.5],
            }
        ),
        shards / "file-000.parquet",
    )

    result = get_project_thumbnail_png(tmp_path, 64, 48)

    assert result is not None
    png, video_path, episode = result
    assert video_path == tmp_path / "chunk-000-file-001.mp4"
    assert episode == 3
    with av.open(BytesIO(png)) as image:
        rgb = next(image.decode(video=0)).to_ndarray(format="rgb24")
    assert rgb.shape == (48, 64, 3)
    assert rgb[:, :, 2].mean() > 230
