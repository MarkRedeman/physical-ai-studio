"""Compatibility imports for UVC repair, now owned by the USB camera plugin."""

from physicalai_uvc_plugin.frame_interval import fix_device_frame_interval, fix_zero_frame_intervals

__all__ = ["fix_device_frame_interval", "fix_zero_frame_intervals"]
