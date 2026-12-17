import json
from pathlib import Path

import numpy as np
import pytest
import torch

from isharaai_ml.alphabet_model import AlphabetCNN
from isharaai_ml.metrics import compute_metrics
from isharaai_ml.model import IsharaLSTM

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"


def test_alphabet_cnn_forward_shape():
    model = AlphabetCNN(num_classes=37).eval()
    with torch.no_grad():
        out = model(torch.zeros(2, 3, 96, 96))
    assert out.shape == (2, 37)


def test_lstm_forward_shape():
    model = IsharaLSTM(num_classes=50).eval()
    with torch.no_grad():
        out = model(torch.zeros(2, 30, 126))
    assert out.shape == (2, 50)


def test_compute_metrics_toy():
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]
    m = compute_metrics(y_true, y_pred, ["a", "b", "c"])
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["per_class"]["b"]["recall"] == pytest.approx(1.0)
    assert m["per_class"]["a"]["support"] == 2
    assert np.array(m["confusion_matrix"]).sum() == 6
    assert 0.0 <= m["macro_f1"] <= 1.0


def test_alphabet_onnx_artifact_loads_and_shape():
    onnx_path = ARTIFACTS / "isharaai_alphabet.onnx"
    if not onnx_path.exists():
        pytest.skip("alphabet ONNX artifact not built yet")
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path),
                                   providers=["CPUExecutionProvider"])
    out = session.run(None, {session.get_inputs()[0].name:
                             np.zeros((1, 3, 96, 96), dtype=np.float32)})[0]
    assert out.shape == (1, 37)


def test_labels_json_contract_if_present():
    labels_path = ARTIFACTS / "labels.json"
    if not labels_path.exists():
        pytest.skip("labels.json not built yet")
    labels = json.loads(labels_path.read_text())
    assert len(labels) == 50
    assert labels[0] == "hello" and labels[-1] == "wait"


def test_dynamic_onnx_artifact_loads_and_shape():
    onnx_path = ARTIFACTS / "isharaai_dynamic.onnx"
    if not onnx_path.exists():
        pytest.skip("dynamic ONNX artifact not built yet")
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path),
                                   providers=["CPUExecutionProvider"])
    out = session.run(None, {session.get_inputs()[0].name:
                             np.zeros((2, 30, 126), dtype=np.float32)})[0]
    assert out.shape == (2, 70)
