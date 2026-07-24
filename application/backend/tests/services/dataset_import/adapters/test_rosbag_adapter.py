from __future__ import annotations

import zipfile
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock
from uuid import uuid4

import numpy as np
import pyarrow.parquet as pq
import pytest
from physicalai.data.archive_safety import SafeZipArchive
from rosbags.rosbag2 import StoragePlugin, Writer
from rosbags.typesys import Stores, get_typestore

from internal_datasets.lerobot.lerobot_dataset import InternalLeRobotDataset
from schemas.dataset_import_job import (
    DatasetImportFinalizeInput,
    DatasetImportJobPayload,
    DatasetManifest,
    RosbagBag,
    RosbagDiscovery,
    RosbagImportMapping,
    RosbagStreamMapping,
    RosbagTopic,
)
from services.dataset_import.adapters.rosbag import RosbagAdapter

if TYPE_CHECKING:
    from pathlib import Path


def _write_zip(path: Path, files: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)


def _archive(path: Path) -> SafeZipArchive:
    return SafeZipArchive(path, max_uncompressed_bytes=5 * 1024 * 1024)


def _metadata() -> bytes:
    return b"""rosbag2_bagfile_information:
  storage_identifier: mcap
  duration: {nanoseconds: 2000000000}
  topics_with_message_count:
    - topic_metadata: {name: /joint_states, type: sensor_msgs/msg/JointState}
      message_count: 40
    - topic_metadata: {name: /commands, type: std_msgs/msg/Float64MultiArray}
      message_count: 40
"""


def _payload(mapping: RosbagImportMapping | None = None) -> DatasetImportJobPayload:
    return DatasetImportJobPayload(
        archive_staging_id=uuid4(),
        finalize_input=DatasetImportFinalizeInput(environment_id=uuid4(), rosbag_mapping=mapping) if mapping else None,
    )


def _valid_mapping() -> RosbagImportMapping:
    return RosbagImportMapping(
        fps=20,
        streams=[
            RosbagStreamMapping(
                id="state",
                key="observation.state",
                topic="/joint_states",
                message_type="sensor_msgs/msg/JointState",
                selectors=["position.j1"],
            ),
            RosbagStreamMapping(
                id="action",
                key="action",
                topic="/commands",
                message_type="std_msgs/msg/Float64MultiArray",
            ),
        ],
    )


def test_detects_mcap_bag_in_nested_directory(tmp_path: Path) -> None:
    path = tmp_path / "bag.zip"
    _write_zip(path, {"recording/metadata.yaml": _metadata(), "recording/data_0.mcap": b"mcap"})

    matched, report = RosbagAdapter().detect(_archive(path))

    assert matched
    assert report.is_valid


def test_rejects_metadata_without_rosbag_storage(tmp_path: Path) -> None:
    path = tmp_path / "invalid.zip"
    _write_zip(path, {"recording/metadata.yaml": _metadata()})

    matched, report = RosbagAdapter().detect(_archive(path))

    assert not matched
    assert "storage file" in report.messages[0].message


def test_build_draft_discovers_bag_topics(tmp_path: Path) -> None:
    path = tmp_path / "bag.zip"
    _write_zip(path, {"metadata.yaml": _metadata(), "data_0.mcap": b"mcap"})

    manifest, report = RosbagAdapter().build_draft(_archive(path), _payload())

    assert manifest.rosbag is not None
    assert manifest.statistics.episode_count == 1
    assert manifest.rosbag.bags[0].storage_id == "mcap"
    assert manifest.rosbag.bags[0].topics[0].name == "/joint_states"
    assert {topic.name: topic.mapping_role for topic in manifest.rosbag.mappable_topics} == {
        "/joint_states": "state",
        "/commands": "action",
    }
    assert report.is_valid


def test_draft_lists_only_supported_topics_shared_by_every_bag(tmp_path: Path) -> None:
    path = tmp_path / "bags.zip"
    _write_zip(
        path,
        {
            "one/metadata.yaml": _metadata(),
            "one/data.mcap": b"mcap",
            "two/metadata.yaml": _metadata().replace(b"Float64MultiArray", b"Float32MultiArray"),
            "two/data.mcap": b"mcap",
            "unrelated/metadata.yaml": b"not a bag",
        },
    )

    manifest, report = RosbagAdapter().build_draft(_archive(path), _payload())

    assert report.is_valid
    assert manifest.rosbag is not None
    assert [topic.name for topic in manifest.rosbag.mappable_topics] == ["/joint_states"]


def test_precommit_requires_complete_mapping() -> None:
    payload = _payload()
    payload.finalize_input = DatasetImportFinalizeInput(environment_id=uuid4())
    report = RosbagAdapter().validate_pre_commit(payload)
    assert not report.is_valid
    assert "mapping" in report.messages[0].message.lower()


def test_precommit_validates_topics_across_bags() -> None:
    payload = _payload(_valid_mapping())
    payload.dataset_manifest_draft = DatasetManifest(
        rosbag=RosbagDiscovery(
            bags=[
                RosbagBag(
                    path="episode-0",
                    topics=[RosbagTopic(name="/joint_states", message_type="sensor_msgs/msg/JointState")],
                )
            ]
        )
    )

    report = RosbagAdapter().validate_pre_commit(payload)

    assert not report.is_valid
    assert any("/commands" in message.message for message in report.messages)


def test_decodes_standard_messages_without_ros_runtime() -> None:
    adapter = RosbagAdapter()
    joint_state = SimpleNamespace(name=["joint_1", "joint_2"], position=[1.0, 2.0])
    twist = SimpleNamespace(
        linear=SimpleNamespace(x=1.0, y=2.0, z=3.0),
        angular=SimpleNamespace(x=4.0, y=5.0, z=6.0),
    )

    assert adapter._decode(joint_state, "sensor_msgs/msg/JointState", []).tolist() == [1.0, 2.0]
    assert adapter._decode(twist, "geometry_msgs/msg/Twist", ["linear.x", "angular.z"]).tolist() == [1.0, 6.0]


def test_decodes_joint_trajectory_with_named_positions() -> None:
    adapter = RosbagAdapter()
    trajectory = SimpleNamespace(
        joint_names=["arm_l_joint1", "gripper_l_joint1"],
        points=[SimpleNamespace(positions=[1.0, 2.0])],
    )

    assert adapter._decode(trajectory, "trajectory_msgs/msg/JointTrajectory", []).tolist() == [1.0, 2.0]
    assert adapter._decode(trajectory, "trajectory_msgs/msg/JointTrajectory", ["gripper_l_joint1"]).tolist() == [2.0]


def test_rejects_invalid_joint_trajectory() -> None:
    adapter = RosbagAdapter()

    try:
        adapter._decode(SimpleNamespace(joint_names=[], points=[]), "trajectory_msgs/msg/JointTrajectory", [])
    except ValueError as error:
        assert "no points" in str(error)
    else:
        raise AssertionError("Expected empty JointTrajectory to be rejected.")


def test_precommit_accepts_multiple_numeric_streams_for_action() -> None:
    mapping = _valid_mapping()
    mapping.streams[1].message_type = "trajectory_msgs/msg/JointTrajectory"
    mapping.streams.append(
        RosbagStreamMapping(
            id="action_right",
            key="action",
            topic="/commands-right",
            message_type="trajectory_msgs/msg/JointTrajectory",
        )
    )

    report = RosbagAdapter().validate_pre_commit(_payload(mapping))

    assert report.is_valid


def test_precommit_rejects_unsupported_message_type() -> None:
    mapping = _valid_mapping()
    mapping.streams[1].message_type = "unsupported_msgs/msg/Command"
    report = RosbagAdapter().validate_pre_commit(_payload(mapping))

    assert not report.is_valid
    assert any("unsupported type" in message.message for message in report.messages)


def _write_timed_bag(path: Path, storage: StoragePlugin) -> None:
    typestore = get_typestore(Stores.ROS2_HUMBLE)
    types = typestore.types
    state_type = "sensor_msgs/msg/JointState"
    action_type = "std_msgs/msg/Float64MultiArray"
    empty = np.array([], dtype=np.float64)
    # Header time intentionally differs from the bag's receive-time clock.
    header = types["std_msgs/msg/Header"](types["builtin_interfaces/msg/Time"](42, 0), "")
    layout = types["std_msgs/msg/MultiArrayLayout"]([], 0)
    with Writer(path, version=9, storage_plugin=storage) as writer:
        state = writer.add_connection("/joint_states", state_type, typestore=typestore)
        action = writer.add_connection("/commands", action_type, typestore=typestore)
        for time_ms, connection, value in [
            (0, state, 10),
            (0, action, 1),
            (75, action, 2),
            (90, state, 20),
            (500, state, 30),
            (500, action, 0),
        ]:
            values = np.array([value], dtype=np.float64)
            message = (
                types[state_type](header, ["j1"], values, empty, empty)
                if connection == state
                else types[action_type](layout, values)
            )
            writer.write(
                connection, 1_000_000_000 + time_ms * 1_000_000, typestore.serialize_cdr(message, connection.msgtype)
            )


@pytest.mark.parametrize("storage", [StoragePlugin.MCAP, StoragePlugin.SQLITE3])
async def test_commit_resamples_real_bag_without_lookahead_and_splits_gaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, storage: StoragePlugin
) -> None:
    bag_dir = tmp_path / "bag"
    _write_timed_bag(bag_dir, storage)
    path = tmp_path / "bags.zip"
    _write_zip(path, {f"bag/{file.name}": file.read_bytes() for file in bag_dir.iterdir()})
    archive = _archive(path)
    adapter = RosbagAdapter()
    payload = _payload(_valid_mapping())
    payload.dataset_manifest_draft, report = adapter.build_draft(archive, payload)
    assert report.is_valid
    assert adapter.validate_pre_commit(payload).is_valid

    settings = SimpleNamespace(
        cache_dir=tmp_path / "cache", datasets_dir=tmp_path / "datasets", data_import_min_free_bytes=0
    )
    monkeypatch.setattr("services.dataset_import.adapters.rosbag.get_settings", lambda: settings)
    persist = AsyncMock(side_effect=lambda dataset: dataset)
    dataset = await adapter.commit(payload, uuid4(), archive, persist_dataset=persist)

    persist.assert_awaited_once_with(dataset)
    root = settings.datasets_dir / str(dataset.id)
    data = pq.read_table(root / "data")
    assert data["observation.state"].to_pylist() == [10.0, 10.0, 20.0, 20.0, 30.0]
    assert data["episode_index"].to_pylist() == [0, 0, 0, 0, 1]
    episodes = InternalLeRobotDataset(root).get_episodes()
    assert [episode.actions for episode in episodes] == [[[1.0], [1.0], [2.0], [2.0]], [[0.0]]]
