"""Camera recipes and exception-safe preview ownership."""

import asyncio
import threading
from unittest.mock import MagicMock, patch

import anyio
import pytest

from schemas.project_camera import CameraAdapter
from utils.camera_factory import build_camera_config, build_shared_camera, connected_shared_camera


@pytest.mark.parametrize("output_type,enable_depth", [(None, False), ("color", False), ("depth", True), ("both", True)])
def test_realsense_depth_streaming_follows_requested_output(output_type: str | None, enable_depth: bool) -> None:
    payload: dict[str, int | str] = {"width": 640, "height": 480, "fps": 30}
    if output_type is not None:
        payload["output_type"] = output_type
    camera = CameraAdapter.validate_python(
        {
            "driver": "realsense",
            "name": "wrist",
            "fingerprint": {"serial": "test-serial"},
            "hardware_name": None,
            "payload": payload,
        }
    )

    recipe = build_camera_config(camera)
    assert recipe.class_path == "physicalai.capture.RealSenseCamera"
    assert recipe.init_args == {
        "serial_number": "test-serial",
        "width": 640,
        "height": 480,
        "fps": 30,
        "enable_depth": enable_depth,
    }

    with patch("utils.camera_factory.SharedCamera") as shared:
        build_shared_camera(camera)
    assert shared.call_args.kwargs["camera"] == recipe


def test_uvc_recipe_does_not_receive_a_depth_option() -> None:
    camera = CameraAdapter.validate_python(
        {
            "driver": "usb_camera",
            "name": "front",
            "fingerprint": {"serial": "test-serial"},
            "hardware_name": None,
            "payload": {"width": 640, "height": 480, "fps": 30},
        }
    )
    assert "enable_depth" not in build_camera_config(camera).init_args


@pytest.mark.parametrize("fail", [False, True])
def test_preview_releases_a_failed_or_successful_attachment(fail: bool) -> None:
    camera = MagicMock()
    if fail:
        camera.connect.side_effect = RuntimeError("connect failed")

    async def preview() -> None:
        async with connected_shared_camera(camera) as connected:
            assert connected is camera
            camera.disconnect.assert_not_called()

    if fail:
        with pytest.raises(RuntimeError, match="connect failed"):
            asyncio.run(preview())
    else:
        asyncio.run(preview())
    camera.disconnect.assert_called_once()


@pytest.mark.parametrize("connect_fails", [False, True])
@pytest.mark.parametrize("cancellations", [1, 2])
def test_cancelled_preview_waits_for_connect_before_releasing(connect_fails: bool, cancellations: int) -> None:
    camera = MagicMock()
    started, release = threading.Event(), threading.Event()
    events = []

    def connect() -> None:
        started.set()
        assert release.wait(5), "test did not release connect"
        events.append("connect finished")
        if connect_fails:
            raise RuntimeError("connect failed after cancellation")

    camera.connect.side_effect = connect
    camera.disconnect.side_effect = lambda: events.append("disconnected")

    async def preview() -> None:
        async with connected_shared_camera(camera):
            pytest.fail("a cancelled connect must not yield the camera")

    async def run() -> None:
        task = asyncio.create_task(preview())
        try:
            assert await asyncio.to_thread(started.wait, 5)
            for _ in range(cancellations):
                task.cancel()
                await asyncio.sleep(0)
                camera.disconnect.assert_not_called()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)

    asyncio.run(run())
    assert events == ["connect finished", "disconnected"]


def test_preview_preserves_connection_error_when_cleanup_fails() -> None:
    camera = MagicMock()
    camera.connect.side_effect = RuntimeError("original connection error")
    camera.disconnect.side_effect = RuntimeError("cleanup error")

    async def preview() -> None:
        async with connected_shared_camera(camera):
            pytest.fail("failed connect must not yield")

    with pytest.raises(RuntimeError, match="original connection error"):
        asyncio.run(preview())
    camera.disconnect.assert_called_once()


def test_anyio_cancellation_does_not_abandon_connect() -> None:
    camera = MagicMock()
    started, release = threading.Event(), threading.Event()
    events = []

    def connect() -> None:
        started.set()
        assert release.wait(5)
        events.append("connect finished")

    camera.connect.side_effect = connect
    camera.disconnect.side_effect = lambda: events.append("disconnected")

    async def preview() -> None:
        async with connected_shared_camera(camera):
            await anyio.sleep_forever()

    async def run() -> None:
        async with anyio.create_task_group() as group:
            group.start_soon(preview)
            try:
                assert await anyio.to_thread.run_sync(started.wait, 5)
                group.cancel_scope.cancel()
                camera.disconnect.assert_not_called()
            finally:
                release.set()

    anyio.run(run)
    assert events == ["connect finished", "disconnected"]
