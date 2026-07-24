from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

import cv2
import numpy as np
import yaml
from lerobot.configs.video import RGBEncoderConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from physicalai.data.archive_safety import SafeZipArchive, check_disk_headroom
from rosbags.highlevel import AnyReader

from schemas import Dataset
from schemas.dataset_import_job import (
    DatasetImportJobPayload,
    DatasetImportSource,
    DatasetManifest,
    DatasetManifestRecordingSchema,
    DatasetManifestStatistics,
    ImportValidationReport,
    RosbagBag,
    RosbagDiscovery,
    RosbagImportMapping,
    RosbagStreamMapping,
    RosbagTopic,
)
from settings import get_settings

from .base import DatasetImportAdapter

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from schemas.dataset_import_job import RosbagMappingRole

_NS_PER_SECOND = 1_000_000_000


class RosbagAdapter(DatasetImportAdapter):
    """Convert standard ROS 2 MCAP/sqlite bags without requiring ROS 2."""

    source = DatasetImportSource.ROS_BAG
    _STORAGE_SUFFIXES = (".mcap", ".db3")
    _MESSAGE_ROLES: dict[str, RosbagMappingRole] = {
        "sensor_msgs/msg/JointState": "state",
        "trajectory_msgs/msg/JointTrajectory": "action",
        "geometry_msgs/msg/Twist": "action",
        "std_msgs/msg/Float64MultiArray": "action",
        "sensor_msgs/msg/CompressedImage": "camera",
    }

    @classmethod
    def _bag_roots(cls, archive: SafeZipArchive) -> tuple[list[str], bool]:
        metadata_roots: set[str] = set()
        storage_roots: set[str] = set()
        for name in archive.iter_normalized_names():
            parent, _, filename = name.rpartition("/")
            if filename == "metadata.yaml":
                metadata_roots.add(parent)
            elif filename.lower().endswith(cls._STORAGE_SUFFIXES):
                storage_roots.add(parent)
        return sorted(metadata_roots & storage_roots), bool(metadata_roots)

    def detect(self, archive: SafeZipArchive) -> tuple[bool, ImportValidationReport]:
        report = ImportValidationReport()
        roots, has_metadata = self._bag_roots(archive)
        if roots:
            return True, report
        if has_metadata:
            report.add_error(
                "ROS bag metadata.yaml was found, but no .mcap or .db3 storage file was found alongside it."
            )
        else:
            report.add_error("No ROS 2 bag directory was found (expected metadata.yaml and a .mcap or .db3 file).")
        return False, report

    @staticmethod
    def _read_metadata(archive: SafeZipArchive, root: str, report: ImportValidationReport) -> dict:
        metadata_name = f"{root}/metadata.yaml" if root else "metadata.yaml"
        raw = archive.read_bytes(metadata_name)
        if raw is None:
            report.add_error(f"Could not read '{metadata_name}'.")
            return {}
        try:
            parsed = yaml.safe_load(raw) or {}
        except yaml.YAMLError:
            report.add_error(f"Could not parse '{metadata_name}'.")
            return {}
        if not isinstance(parsed, dict):
            report.add_error(f"'{metadata_name}' must contain a YAML mapping.")
            return {}
        return parsed

    @staticmethod
    def _bag_from_metadata(root: str, metadata: dict) -> RosbagBag:
        info = metadata.get("rosbag2_bagfile_information", {})
        if not isinstance(info, dict):
            info = {}
        topics: list[RosbagTopic] = []
        entries = info.get("topics_with_message_count", [])
        if isinstance(entries, list):
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                topic_metadata = entry.get("topic_metadata", {})
                if not isinstance(topic_metadata, dict):
                    continue
                name, message_type = topic_metadata.get("name"), topic_metadata.get("type")
                if isinstance(name, str) and isinstance(message_type, str):
                    count = entry.get("message_count", 0)
                    topics.append(
                        RosbagTopic(
                            name=name,
                            message_type=message_type,
                            message_count=count if isinstance(count, int) else 0,
                        )
                    )
        duration = info.get("duration", {})
        duration_ns = duration.get("nanoseconds") if isinstance(duration, dict) else None
        return RosbagBag(
            path=root or ".",
            storage_id=info.get("storage_identifier") if isinstance(info.get("storage_identifier"), str) else None,
            duration_ns=duration_ns if isinstance(duration_ns, int) else None,
            topics=topics,
        )

    def build_draft(
        self,
        archive: SafeZipArchive,
        payload: DatasetImportJobPayload,  # noqa: ARG002
    ) -> tuple[DatasetManifest, ImportValidationReport]:
        report = ImportValidationReport()
        bags: list[RosbagBag] = []
        roots, _ = self._bag_roots(archive)
        for root in roots:
            bag = self._bag_from_metadata(root, self._read_metadata(archive, root, report))
            if not bag.topics:
                report.add_warning(f"Bag '{bag.path}' does not declare any topics in metadata.yaml.")
            bags.append(bag)

        if not bags:
            report.add_error("No usable ROS 2 bags were found in the archive.")

        topics_by_bag = [{(topic.name, topic.message_type) for topic in bag.topics} for bag in bags]
        common_topics = set.intersection(*topics_by_bag) if topics_by_bag else set()
        mappable_topics = [
            RosbagTopic(name=name, message_type=message_type, mapping_role=self._MESSAGE_ROLES[message_type])
            for name, message_type in sorted(common_topics)
            if message_type in self._MESSAGE_ROLES
        ]

        return (
            DatasetManifest(
                source_type=self.source,
                statistics=DatasetManifestStatistics(episode_count=len(bags)),
                dataset_schema=DatasetManifestRecordingSchema(),
                rosbag=RosbagDiscovery(bags=bags, mappable_topics=mappable_topics),
            ),
            report,
        )

    def validate_pre_commit(self, payload: DatasetImportJobPayload) -> ImportValidationReport:  # noqa: PLR0912
        report = ImportValidationReport()
        if payload.finalize_input is None:
            report.add_error("Finalize input is required before commit.")
            return report
        mapping = payload.finalize_input.rosbag_mapping
        if mapping is None:
            report.add_error("A ROS bag mapping is required before conversion.")
            return report

        stream_ids = [stream.id for stream in mapping.streams]
        if len(stream_ids) != len(set(stream_ids)):
            report.add_error("ROS bag mapping stream IDs must be unique.")
        image_keys = [stream.key for stream in mapping.streams if stream.key.startswith("observation.images.")]
        if len(image_keys) != len(set(image_keys)):
            report.add_error("ROS bag image output keys must be unique.")
        if sum(stream.key == "observation.state" for stream in mapping.streams) != 1 or not any(
            stream.key == "action" for stream in mapping.streams
        ):
            report.add_error("ROS bag mapping must include one state stream and at least one action stream.")
        for stream in mapping.streams:
            role = self._MESSAGE_ROLES.get(stream.message_type)
            if role is None:
                report.add_error(f"Mapping '{stream.key}' uses unsupported type '{stream.message_type}'.")
            elif not (
                (role == "camera" and stream.key.startswith("observation.images."))
                or (role == "state" and stream.key == "observation.state")
                or (role == "action" and stream.key == "action")
            ):
                report.add_error(f"Mapping '{stream.key}' does not match the output role of '{stream.message_type}'.")
        draft = payload.dataset_manifest_draft
        if draft and draft.rosbag:
            for bag in draft.rosbag.bags:
                topic_types = {topic.name: topic.message_type for topic in bag.topics}
                for stream in mapping.streams:
                    actual_type = topic_types.get(stream.topic)
                    if actual_type is None:
                        report.add_error(f"Required topic '{stream.topic}' is missing from bag '{bag.path}'.")
                    elif actual_type is not None and actual_type != stream.message_type:
                        report.add_error(
                            f"Topic '{stream.topic}' in bag '{bag.path}' has type '{actual_type}', "
                            f"not expected '{stream.message_type}'."
                        )
        return report

    @staticmethod
    def _validate_output(destination: Path) -> None:
        required = (destination / "meta" / "info.json", destination / "meta" / "tasks.parquet")
        if not all(path.is_file() for path in required):
            raise ValueError("ROS bag converter did not produce required LeRobot v3 metadata.")
        if not any(path.is_file() for path in (destination / "data").glob("chunk-*/file-*.parquet")):
            raise ValueError("ROS bag converter did not produce LeRobot v3 Parquet data.")

    @staticmethod
    def _decode(message: object, message_type: str, selectors: list[str]) -> np.ndarray:  # noqa: PLR0911
        if message_type == "sensor_msgs/msg/JointState":
            values = np.asarray(getattr(message, "position"), dtype=np.float32)
            if not selectors:
                return values
            names = list(getattr(message, "name"))
            selected = [values[names.index(selector.removeprefix("position."))] for selector in selectors]
            return np.asarray(selected, dtype=np.float32)
        if message_type == "trajectory_msgs/msg/JointTrajectory":
            points = list(getattr(message, "points", []))
            if not points:
                raise ValueError("JointTrajectory message has no points.")
            values = np.asarray(getattr(points[0], "positions", []), dtype=np.float32)
            names = list(getattr(message, "joint_names", []))
            if values.size == 0:
                raise ValueError("JointTrajectory first point has no positions.")
            if len(names) != values.size:
                raise ValueError("JointTrajectory joint_names and positions must have the same length.")
            if not selectors:
                return values
            return np.asarray([values[names.index(selector)] for selector in selectors], dtype=np.float32)
        if message_type == "geometry_msgs/msg/Twist":
            linear, angular = getattr(message, "linear"), getattr(message, "angular")
            all_values = {
                "linear.x": linear.x,
                "linear.y": linear.y,
                "linear.z": linear.z,
                "angular.x": angular.x,
                "angular.y": angular.y,
                "angular.z": angular.z,
            }
            selected = [all_values[name] for name in selectors] if selectors else list(all_values.values())
            return np.asarray(selected, dtype=np.float32)
        if message_type == "std_msgs/msg/Float64MultiArray":
            return np.asarray(getattr(message, "data"), dtype=np.float32)
        if message_type == "sensor_msgs/msg/CompressedImage":
            image = cv2.imdecode(np.frombuffer(getattr(message, "data"), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Could not decode compressed image frame.")
            return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        raise ValueError(f"Unsupported ROS message type '{message_type}'.")

    @staticmethod
    def _feature_names(message: object, stream: RosbagStreamMapping) -> list[str] | None:
        message_type = stream.message_type
        selectors = stream.selectors
        if message_type == "sensor_msgs/msg/JointState":
            names = list(getattr(message, "name"))
            return [selector.removeprefix("position.") for selector in selectors] if selectors else names
        if message_type == "trajectory_msgs/msg/JointTrajectory":
            names = list(getattr(message, "joint_names"))
            return list(selectors) if selectors else names
        return None

    def _inspect_features(self, bag_dirs: list[Path], mapping: RosbagImportMapping) -> dict:  # noqa: PLR0912
        selected: dict[str, list[RosbagStreamMapping]] = {}
        for stream in mapping.streams:
            selected.setdefault(stream.topic, []).append(stream)
        samples: dict[str, tuple[np.ndarray, list[str] | None]] = {}
        for bag_dir in bag_dirs:
            bag_samples: dict[str, tuple[np.ndarray, list[str] | None]] = {}
            with AnyReader([bag_dir]) as reader:
                connections = [connection for connection in reader.connections if connection.topic in selected]
                for connection, _timestamp, rawdata in reader.messages(connections=connections):
                    message = reader.deserialize(rawdata, connection.msgtype)
                    for stream in selected[connection.topic]:
                        if stream.id in bag_samples:
                            continue
                        value = self._decode(message, stream.message_type, stream.selectors)
                        bag_samples[stream.id] = (value, self._feature_names(message, stream))
                    if len(bag_samples) == len(mapping.streams):
                        break
            missing = [stream.id for stream in mapping.streams if stream.id not in bag_samples]
            if missing:
                raise ValueError(
                    f"Bag '{bag_dir.name}' has no readable message for required stream(s): {', '.join(missing)}."
                )
            for stream_id, sample in bag_samples.items():
                if stream_id in samples:
                    reference_value, reference_names = samples[stream_id]
                    value, names = sample
                    if reference_value.shape != value.shape or reference_names != names:
                        raise ValueError(f"Stream '{stream_id}' has inconsistent shape or feature names across bags.")
                else:
                    samples[stream_id] = sample
        features = {}
        for stream in mapping.streams:
            value, names = samples[stream.id]
            if stream.key.startswith("observation.images."):
                features[stream.key] = {"dtype": "video", "shape": tuple(value.shape), "names": None}
            else:
                feature_names = names or [f"{stream.id}_{index}" for index in range(int(value.size))]
                if stream.key not in features:
                    features[stream.key] = {"dtype": "float32", "shape": (0,), "names": []}
                features[stream.key]["shape"] = (features[stream.key]["shape"][0] + int(value.size),)
                features[stream.key]["names"].extend(feature_names)
        return features

    @staticmethod
    def _build_frame(
        streams: list[RosbagStreamMapping], latest: dict[str, tuple[int, np.ndarray]], tick_ns: int, task: str
    ) -> dict[str, object] | None:
        frame: dict[str, object] = {"task": task}
        numeric: dict[str, list[np.ndarray]] = {}
        for stream in streams:
            is_camera = stream.key.startswith("observation.images.")
            sample = latest.get(stream.id)
            max_age_ns = 200_000_000 if is_camera else 100_000_000
            if sample is None or not 0 <= tick_ns - sample[0] <= max_age_ns:
                return None
            if is_camera:
                frame[stream.key] = sample[1]
            else:
                numeric.setdefault(stream.key, []).append(sample[1])
        frame.update({key: np.concatenate(values) for key, values in numeric.items()})
        return frame

    def _convert_bag(
        self,
        dataset: LeRobotDataset,
        bag_dir: Path,
        mapping: RosbagImportMapping,
        task: str,
    ) -> None:
        streams: dict[str, list[RosbagStreamMapping]] = {}
        for stream in mapping.streams:
            streams.setdefault(stream.topic, []).append(stream)
        latest: dict[str, tuple[int, np.ndarray]] = {}
        start_ns: int | None = None
        frame_index = episode_frames = emitted_frames = 0

        def emit_before(start_ns: int, limit_ns: int) -> None:
            nonlocal frame_index, episode_frames, emitted_frames
            while (tick_ns := start_ns + frame_index * _NS_PER_SECOND // mapping.fps) < limit_ns:
                frame = self._build_frame(mapping.streams, latest, tick_ns, task)
                if frame is None:
                    # Preserve fixed-FPS timing by ending the episode at the gap. Without a new
                    # message no later tick before the limit can become complete.
                    if episode_frames:
                        dataset.save_episode()
                        episode_frames = 0
                    frame_index = ((limit_ns - start_ns) * mapping.fps + _NS_PER_SECOND - 1) // _NS_PER_SECOND
                    return
                dataset.add_frame(frame)
                frame_index += 1
                episode_frames += 1
                emitted_frames += 1

        with AnyReader([bag_dir]) as reader:
            connections = [connection for connection in reader.connections if connection.topic in streams]
            last_receive_ns = 0
            for connection, receive_ns, rawdata in reader.messages(connections=connections):
                if start_ns is None:
                    start_ns = receive_ns
                # The reader orders messages by receive time. Wait for all messages at a
                # tick before writing it, without looking ahead or mixing clock domains.
                emit_before(start_ns, receive_ns)
                message = reader.deserialize(rawdata, connection.msgtype)
                for stream in streams[connection.topic]:
                    latest[stream.id] = (receive_ns, self._decode(message, stream.message_type, stream.selectors))
                last_receive_ns = receive_ns
            if start_ns is not None:
                emit_before(start_ns, last_receive_ns + 1)
        if not emitted_frames:
            raise ValueError(f"Bag '{bag_dir.name}' did not yield a complete frame.")
        if episode_frames:
            dataset.save_episode()

    async def commit(
        self,
        payload: DatasetImportJobPayload,
        project_id: UUID,
        archive: SafeZipArchive,
        persist_dataset: Callable[[Dataset], Awaitable[Dataset]],
    ) -> Dataset:
        if payload.finalize_input is None or payload.finalize_input.rosbag_mapping is None:
            raise ValueError("Cannot convert ROS bag without finalized mapping.")
        settings = get_settings()
        settings.datasets_dir.mkdir(parents=True, exist_ok=True)
        check_disk_headroom(
            settings.datasets_dir,
            required_bytes=archive.estimated_uncompressed_size(),
            min_free_bytes=settings.data_import_min_free_bytes,
        )
        dataset_id = uuid4()
        destination = settings.datasets_dir / str(dataset_id)
        try:
            settings.cache_dir.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix="rosbag-", dir=settings.cache_dir) as raw_dir:
                archive.extract_to(Path(raw_dir), min_free_bytes=settings.data_import_min_free_bytes)
                roots, _ = self._bag_roots(archive)
                bag_dirs = [Path(raw_dir) / root for root in roots]
                if not bag_dirs:
                    raise ValueError("No ROS bag directories were extracted.")
                mapping = payload.finalize_input.rosbag_mapping
                features = await asyncio.to_thread(self._inspect_features, bag_dirs, mapping)
                dataset = LeRobotDataset.create(
                    repo_id=str(dataset_id),
                    root=destination,
                    robot_type=mapping.robot_type or None,
                    fps=mapping.fps,
                    features=features,
                    rgb_encoder=RGBEncoderConfig(vcodec="h264", preset="fast", crf=23),
                )
                for bag_dir in bag_dirs:
                    await asyncio.to_thread(
                        self._convert_bag,
                        dataset,
                        bag_dir,
                        mapping,
                        payload.finalize_input.default_task,
                    )
                await asyncio.to_thread(dataset.finalize)
            self._validate_output(destination)
            return await persist_dataset(
                Dataset(
                    id=dataset_id,
                    name=payload.dataset_name or "Imported ROS Bag Dataset",
                    default_task=payload.finalize_input.default_task,
                    project_id=project_id,
                    environment_id=payload.finalize_input.environment_id,
                )
            )
        except Exception:
            shutil.rmtree(destination, ignore_errors=True)
            raise
