"""ONNX export + verification helpers (opset 17, dynamic batch)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn


def export_onnx(model: nn.Module, dummy_input: torch.Tensor,
                output_path: str | Path, input_name: str = "input",
                output_name: str = "logits") -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        input_names=[input_name],
        output_names=[output_name],
        dynamic_axes={input_name: {0: "batch"}, output_name: {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    return output_path


def verify_onnx(onnx_path: str | Path, model: nn.Module,
                sample: np.ndarray) -> dict:
    """Run ONNX Runtime on ``sample`` and compare argmax with PyTorch."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path),
                                   providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    ort_out = session.run(None, {input_name: sample.astype(np.float32)})[0]
    model.eval()
    with torch.no_grad():
        torch_out = model(torch.from_numpy(sample.astype(np.float32))).numpy()
    return {
        "onnx_input_shape": session.get_inputs()[0].shape,
        "onnx_output_shape": list(ort_out.shape),
        "argmax_match": bool(np.array_equal(ort_out.argmax(1),
                                            torch_out.argmax(1))),
        "max_abs_logit_diff": float(np.abs(ort_out - torch_out).max()),
    }
