import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent


def test_studio_starts_without_importing_ml_frameworks(tmp_path: Path) -> None:
    script = dedent(r"""
        import sys
        import warnings
        from unittest.mock import patch

        from cryptography.utils import CryptographyDeprecationWarning

        warnings.filterwarnings("error", category=CryptographyDeprecationWarning, module=r"asyncssh\.crypto\.")

        from cli import cli
        from cli.database import _run_migrations
        from main import app
        from fastapi.testclient import TestClient
        from plugins.catalog_registry import get_camera_catalog_registry

        _run_migrations()
        with (
            patch("core.lifecycle.sweep_stale_blocks"),
            patch("core.scheduler.Scheduler.start_workers"),
            patch("utils.serial_robot_tools.list_ports.comports", return_value=[]) as scan_ports,
            patch("internal_datasets.lerobot.video_encoding_settings._encode_probe", return_value=True),
            TestClient(app) as client,
        ):
            scan_ports.assert_called_once_with()
            get_camera_catalog_registry()
            for path in (
                "/api/health",
                "/api/system/info",
                "/api/openapi.json",
                "/api/policies/available",
                "/api/policies/backends",
                "/api/policies/act/training-backend/local/huggingface-access",
                "/api/system/video-recording-presets",
            ):
                assert client.get(path).status_code == 200

        heavy = {
            "torch", "torchvision", "torchcodec", "torchao", "triton", "lerobot",
            "diffusers", "transformers", "datasets", "lightning", "openvino", "openvino_tokenizers",
            "cv2", "pandas", "pyarrow", "boto3", "sigstore", "asyncssh", "cli.hf",
        }
        loaded = heavy.intersection(sys.modules)
        assert not loaded, sorted(loaded)

        # The deferred import must still be warning-free on first SSH use.
        import asyncssh
    """)
    backend_dir = Path(__file__).resolve().parents[2]
    env = {
        **os.environ,
        "STORAGE_DIR": str(tmp_path),
        "SETTINGS_FILE": str(tmp_path / "settings.json"),
        "DATABASE_FILE": "startup.db",
        "ALEMBIC_CONFIG_PATH": str(backend_dir / "src/alembic.ini"),
        "ALEMBIC_SCRIPT_LOCATION": str(backend_dir / "src/alembic"),
    }
    result = subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=backend_dir,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
