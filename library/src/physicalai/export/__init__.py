# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Export mixins module."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

from .backends import ExportBackend

if TYPE_CHECKING:
    from .hooks import compress_weights_executorch_openvino_int8_sym, compress_weights_openvino_int8_sym
    from .mixin_policy import ExportablePolicyMixin


def __getattr__(name: str) -> Any:  # noqa: ANN401 - module exports have distinct types
    """Load export implementations only when callers request them.

    Returns:
        The requested mixin or compression hook.

    Raises:
        AttributeError: If the export is unknown.
    """
    if name == "ExportablePolicyMixin":
        return import_module(".mixin_policy", __name__).ExportablePolicyMixin
    if name in {"compress_weights_executorch_openvino_int8_sym", "compress_weights_openvino_int8_sym"}:
        return getattr(import_module(".hooks", __name__), name)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


def get_available_backends() -> list[str]:
    """Get list of available export backends.

    Returns:
        List of backend names as strings.

    Examples:
        >>> from physicalai.export import get_available_backends
        >>> backends = get_available_backends()
        >>> print(backends)
        ['onnx', 'openvino', 'torch', 'executorch']
    """
    return [backend.value for backend in ExportBackend]


__all__ = [
    "ExportBackend",
    "ExportablePolicyMixin",
    "compress_weights_executorch_openvino_int8_sym",
    "compress_weights_openvino_int8_sym",
    "get_available_backends",
]
