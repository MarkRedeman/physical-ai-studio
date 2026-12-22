# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Parameters for the supported model export backends."""

from dataclasses import dataclass, field

from physicalai.inference.manifest import ObservationHistorySpec

from .backends import ExecuTorchDelegate


@dataclass
class ExportParameters:
    """Parameters for exporting a model."""

    exporter_kwargs: dict = field(default_factory=dict)
    preprocessors_specs: list = field(default_factory=list)
    postprocessors_specs: list = field(default_factory=list)
    callbacks_specs: list = field(default_factory=list)
    observation_history: ObservationHistorySpec | None = None


@dataclass
class ONNXExportParameters(ExportParameters):
    """Parameters specific to ONNX export."""

    export_tokenizer: bool = False


@dataclass
class OpenVINOExportParameters(ExportParameters):
    """Parameters specific to OpenVINO export."""

    export_tokenizer: bool = False
    tokenizer_truncation: bool = False
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=lambda: ["action"])
    compress_to_fp16: bool = False
    via_onnx: bool = False


@dataclass
class TorchExportParameters(ExportParameters):
    """Parameters specific to torch export."""

    input_names: list[str] = field(default_factory=lambda: ["observation"])
    output_names: list[str] = field(default_factory=lambda: ["action"])


@dataclass
class ExecuTorchExportParameters(ExportParameters):
    """Parameters specific to ExecuTorch export.

    Attributes:
        delegate: The delegate backend to use for ExecuTorch export.
            Supported values: ``"portable"`` (default), ``"xnnpack"``, ``"openvino"``.
        output_names: Names for model outputs stored in the manifest for inference.
    """

    delegate: ExecuTorchDelegate = "portable"
    output_names: list[str] = field(default_factory=lambda: ["action"])
