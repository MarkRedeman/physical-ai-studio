"""LeRobot writer adapters, loaded only when opening a dataset for recording."""

import logging
from dataclasses import field
from typing import Any

from lerobot.configs import RGBEncoderConfig
from lerobot.configs.video import VIDEO_CODECS_ALIASES, DepthEncoderConfig

from . import video_encoding_settings as settings


class StudioRGBEncoderConfig(RGBEncoderConfig):
    """RGB encoder config with Studio's real encode-probe resolution.

    ``lerobot`` ships no type information, so the inherited dataclass fields
    are re-declared here to keep ``mypy`` able to resolve their types.
    """

    vcodec: str = "libsvtav1"
    pix_fmt: str = "yuv420p"
    g: int | None = 2
    crf: int | float | None = 30
    preset: int | str | None = None
    fast_decode: int = 0
    video_backend: str = "pyav"
    extra_options: dict[str, Any] = field(default_factory=dict)

    def resolve_vcodec(self) -> None:
        self.vcodec = VIDEO_CODECS_ALIASES.get(self.vcodec, self.vcodec)
        if self.vcodec != "auto":
            if settings._is_vcodec_usable(self.vcodec):
                self._apply_default_pix_fmt()
                return
            raise RuntimeError(f"Video codec '{self.vcodec}' is unavailable for encoding")
        for candidate in settings.vcodec_candidates():
            if _candidate_is_viable(candidate):
                if candidate != self.vcodec:
                    self._reset_codec_specific_options(candidate)
                self.vcodec = candidate
                self._apply_default_pix_fmt()
                logging.info("Auto-selected vcodec '%s'", candidate)
                return
        raise RuntimeError("No usable video encoder found for video recording")

    def _reset_codec_specific_options(self, fallback_vcodec: str) -> None:
        """Discard options tied to an unavailable requested encoder.

        Hardware encoders commonly need ``nv12`` and accept string presets such
        as ``veryfast``.  Those values are not necessarily valid for a software
        fallback (for example, libsvtav1 requires yuv420p and a numeric preset).
        Keep codec-independent GOP and quality settings, but allow LeRobot's
        defaults to select a compatible pixel format and preset.
        """
        logging.warning(
            "Falling back from vcodec '%s' to '%s'; resetting pixel format, preset, and extra codec options",
            self.vcodec,
            fallback_vcodec,
        )
        self.pix_fmt = "yuv420p"
        self.preset = None
        self.extra_options = {}

    def _apply_default_pix_fmt(self) -> None:
        if self.pix_fmt == "yuv420p":
            self.pix_fmt = settings._HW_CODEC_PIX_FMTS.get(self.vcodec, self.pix_fmt)

    def get_codec_options(self, encoder_threads: int | None = None, as_strings: bool = False) -> dict[str, Any]:
        options = super().get_codec_options(encoder_threads, as_strings)
        if "preset" in options:
            preset = settings._normalise_preset(self.vcodec, options["preset"])
            # PyAV validates numeric AVOptions as numbers, but its encoder API
            # requires every option value to be a string.
            options["preset"] = str(preset) if as_strings else preset
        if self.vcodec.endswith("_qsv") and "crf" in options:
            options["global_quality"] = options.pop("crf")
        elif self.vcodec.endswith("_vaapi") and "crf" in options:
            options["qp"] = options.pop("crf")
        return options


def _candidate_is_viable(vcodec: str) -> bool:
    if not settings._is_vcodec_usable(vcodec):
        return False
    try:
        StudioRGBEncoderConfig(vcodec=vcodec)
        return True
    except Exception as exc:
        logging.warning("Skipping vcodec '%s': %s", vcodec, exc)
        return False


class _UnsupportedDepthEncoderConfig(DepthEncoderConfig):
    """Keep RGB-only writers independent of LeRobot's unused depth defaults.

    LeRobot 0.6 eagerly constructs and validates a HEVC/gray12le depth encoder
    in both DatasetWriter and StreamingVideoEncoder, even for RGB-only data.
    Studio's LGPL FFmpeg build cannot supply that encoder. Pass an explicit
    placeholder instead, without probing a codec that we never use.

    Replace this placeholder with a validated depth configuration when Studio
    adds depth recording; do not silently encode depth with the RGB settings.
    """

    def __post_init__(self) -> None:
        # Skip the inherited codec resolution and validation, not RGB validation.
        pass

    def get_codec_options(self, encoder_threads: int | None = None, as_strings: bool = False) -> dict[str, Any]:
        raise NotImplementedError("Depth video recording is not supported by Studio")
