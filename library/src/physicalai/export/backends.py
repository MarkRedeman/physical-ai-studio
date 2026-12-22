# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Export backends enumeration and parameters."""

from __future__ import annotations

from enum import StrEnum
from importlib import import_module
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from ._parameters import (
        ExecuTorchExportParameters,
        ExportParameters,
        ONNXExportParameters,
        OpenVINOExportParameters,
        TorchExportParameters,
    )

_PARAMETER_TYPES = {
    "ExecuTorchExportParameters",
    "ExportParameters",
    "ONNXExportParameters",
    "OpenVINOExportParameters",
    "TorchExportParameters",
}


def __getattr__(name: str) -> Any:  # noqa: ANN401 - module exports distinct parameter types
    """Resolve export parameters separately from lightweight format metadata.

    Returns:
        The requested export parameter class.

    Raises:
        AttributeError: If no export parameter class has this name.
    """
    if name in _PARAMETER_TYPES:
        return getattr(import_module("._parameters", __package__), name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


#: Supported ExecuTorch delegate backends.
ExecuTorchDelegate = Literal["portable", "xnnpack", "openvino"]


class ExportBackend(StrEnum):
    """Supported export backends."""

    ONNX = "onnx"
    OPENVINO = "openvino"
    TORCH = "torch"
    EXECUTORCH = "executorch"

    @property
    def extension(self) -> str:
        """Canonical file extension for this backend (including leading dot)."""
        extensions = {
            "onnx": ".onnx",
            "openvino": ".xml",
            "torch": ".pt",
            "executorch": ".pte",
        }
        return extensions[self.value]

    @property
    def parameter_class(self) -> type[ExportParameters]:
        """The class of export parameters for this backend."""
        parameters = import_module("._parameters", __package__)
        parameter_classes = {
            "onnx": parameters.ONNXExportParameters,
            "openvino": parameters.OpenVINOExportParameters,
            "torch": parameters.TorchExportParameters,
            "executorch": parameters.ExecuTorchExportParameters,
        }
        return parameter_classes[self.value]


def get_policy_export_backends(policy: str) -> list[ExportBackend]:
    """Return the declared export formats for a policy without importing its implementation.

    Args:
        policy: First-party policy short name.

    Returns:
        A fresh list of supported formats, or an empty list for an undeclared policy.
    """
    torch = ExportBackend.TORCH
    openvino = ExportBackend.OPENVINO
    executorch = ExportBackend.EXECUTORCH
    onnx = ExportBackend.ONNX
    return {
        "act": [torch, openvino, onnx, executorch],
        "molmoact2": [torch, openvino],
        "pi05": [torch, openvino, executorch],
        "rldx1": [torch, onnx, openvino],
        "smolvla": [torch, openvino, executorch],
        "xr0": [torch, openvino],
    }.get(policy, [])


__all__ = [
    "ExecuTorchDelegate",
    "ExecuTorchExportParameters",
    "ExportBackend",
    "ExportParameters",
    "ONNXExportParameters",
    "OpenVINOExportParameters",
    "TorchExportParameters",
    "get_policy_export_backends",
]
