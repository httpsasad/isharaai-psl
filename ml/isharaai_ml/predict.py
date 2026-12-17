"""CLI prediction with the exported ONNX models.

Alphabet (image):
    python -m isharaai_ml.predict --image hand.png
Dynamic sign (landmark sequence JSON: list of 126-float frames,
or {"frames": [...]}):
    python -m isharaai_ml.predict --sequence frames.json \
        --model artifacts/isharaai_dynamic.onnx \
        --labels artifacts/isharaai_dynamic_labels.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .alphabet import ALPHABET_CLASSES, load_image_tensor
from .features import normalize_sequence, resample_sequence

ML_ROOT = Path(__file__).resolve().parent.parent


def _top_k(logits: np.ndarray, labels: list, k: int = 5) -> list[dict]:
    probs = np.exp(logits - logits.max())
    probs = probs / probs.sum()
    order = np.argsort(-probs)[:k]
    out = []
    for i in order:
        label = labels[int(i)]
        entry = {"index": int(i), "probability": float(probs[i])}
        entry.update(label if isinstance(label, dict) else {"label": label})
        out.append(entry)
    return out


def predict_image(image_path: str, model_path: str) -> list[dict]:
    import onnxruntime as ort

    x = load_image_tensor(image_path)[None]  # [1,3,96,96]
    session = ort.InferenceSession(model_path,
                                   providers=["CPUExecutionProvider"])
    logits = session.run(None, {session.get_inputs()[0].name: x})[0][0]
    return _top_k(logits, ALPHABET_CLASSES)


def predict_sequence(frames, model_path: str, labels: list[str]) -> list[dict]:
    import onnxruntime as ort

    x = normalize_sequence(resample_sequence(
        np.asarray(frames, dtype=np.float32)))[None]
    session = ort.InferenceSession(model_path,
                                   providers=["CPUExecutionProvider"])
    logits = session.run(None, {session.get_inputs()[0].name: x})[0][0]
    return _top_k(logits, labels)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", help="image file for alphabet model")
    parser.add_argument("--sequence", help="JSON file of landmark frames")
    parser.add_argument("--model", default=None)
    parser.add_argument("--labels", default=None,
                        help="labels JSON (sequence mode)")
    args = parser.parse_args()
    if args.image:
        model = args.model or str(
            ML_ROOT / "artifacts" / "isharaai_alphabet.onnx")
        print(json.dumps(predict_image(args.image, model),
                         indent=2, ensure_ascii=False))
    elif args.sequence:
        if not args.model or not args.labels:
            parser.error("--sequence requires --model and --labels")
        data = json.loads(Path(args.sequence).read_text())
        frames = data["frames"] if isinstance(data, dict) else data
        labels = json.loads(Path(args.labels).read_text())
        print(json.dumps(predict_sequence(frames, args.model, labels),
                         indent=2, ensure_ascii=False))
    else:
        parser.error("provide --image or --sequence")


if __name__ == "__main__":
    main()
