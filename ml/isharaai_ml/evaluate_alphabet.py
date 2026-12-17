"""Evaluate the alphabet checkpoint on the held-out test split, export ONNX.

Writes into artifacts/:
  isharaai_alphabet.onnx, alphabet_model.json, metrics.json,
  confusion_matrix.csv, labels.json (50 dynamic-sign contract labels)

Usage:
    python -m isharaai_ml.evaluate_alphabet \
        --data-root data/mendeley_psl_alphabet/extracted
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .alphabet import (ALPHABET_CLASSES, IMAGE_SIZE, MEAN, STD,
                       discover_alphabet_dataset, load_samples_array,
                       stratified_split)
from .alphabet_model import AlphabetCNN
from .export_onnx import export_onnx, verify_onnx
from .features import LABELS as DYNAMIC_LABELS
from .metrics import compute_metrics, write_confusion_csv

ML_ROOT = Path(__file__).resolve().parent.parent

DATASET_PROVENANCE = {
    "name": "Dataset of Pakistan Sign Language (Urdu alphabet hand "
            "configurations), Imran et al.",
    "source_url": "https://data.mendeley.com/datasets/y9svrbh27n/1",
    "doi": "10.17632/y9svrbh27n.1",
    "licence": "CC BY 4.0 (Creative Commons Attribution 4.0 International)",
    "paper": "Imran et al., Data in Brief 36 (2021) 107021, "
             "doi:10.1016/j.dib.2021.107021",
    "type": "real images (webcam captures of PSL Urdu-alphabet hand "
            "configurations); NOT synthetic",
}


@torch.no_grad()
def predict(model, X: np.ndarray, batch_size: int = 128) -> np.ndarray:
    model.eval()
    preds = []
    for i in range(0, len(X), batch_size):
        preds.append(model(torch.from_numpy(X[i:i + batch_size]))
                     .argmax(1).numpy())
    return np.concatenate(preds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint",
                        default=str(ML_ROOT / "artifacts" / "isharaai_alphabet.pt"))
    parser.add_argument("--output-dir", default=str(ML_ROOT / "artifacts"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    samples = discover_alphabet_dataset(args.data_root)
    train, val, test = stratified_split(samples, seed=args.seed)
    counts = Counter(s.label_index for s in samples)

    checkpoint = torch.load(args.checkpoint, map_location="cpu",
                            weights_only=False)
    model = AlphabetCNN(num_classes=len(ALPHABET_CLASSES))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    X_test, y_test = load_samples_array(test)
    y_pred = predict(model, X_test)
    slugs = [c["slug"] for c in ALPHABET_CLASSES]
    metrics = compute_metrics(y_test, y_pred, slugs)
    confusion = metrics.pop("confusion_matrix")

    # Export + verify ONNX (dummy batch and one real test image).
    onnx_path = export_onnx(
        model, torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE),
        output_dir / "isharaai_alphabet.onnx")
    verification = verify_onnx(onnx_path, model, X_test[:1])
    print("ONNX verification:", verification)
    assert verification["onnx_output_shape"] == [1, len(ALPHABET_CLASSES)]
    assert verification["argmax_match"]

    alphabet_model = {
        "model": "isharaai_alphabet.onnx",
        "task": "static Pakistan Sign Language Urdu-alphabet classification",
        "architecture": checkpoint["config"]["architecture"],
        "input": {
            "name": "input", "shape": ["batch", 3, IMAGE_SIZE, IMAGE_SIZE],
            "dtype": "float32", "color": "RGB",
            "preprocessing": f"resize to {IMAGE_SIZE}x{IMAGE_SIZE}, "
                             "scale pixels to [0,1], normalise with "
                             f"mean={list(MEAN)}, std={list(STD)}",
            "mean": list(MEAN), "std": list(STD),
        },
        "output": {"name": "logits", "shape": ["batch", len(ALPHABET_CLASSES)],
                   "dtype": "float32",
                   "note": "raw logits; apply softmax for probabilities"},
        "labels": ALPHABET_CLASSES,
        "label_order_note": "index i of the output = labels[i] "
                            "(Urdu alphabetical order)",
        "dataset": DATASET_PROVENANCE,
    }
    (output_dir / "alphabet_model.json").write_text(
        json.dumps(alphabet_model, indent=2, ensure_ascii=False))
    (output_dir / "labels.json").write_text(
        json.dumps(DYNAMIC_LABELS, indent=2))
    write_confusion_csv(output_dir / "confusion_matrix.csv", slugs, confusion)

    report = {
        "model": "isharaai_alphabet",
        "dataset": {
            **DATASET_PROVENANCE,
            "num_classes": len(ALPHABET_CLASSES),
            "num_images_total": len(samples),
            "data_cleaning": "1,509 image files in the archive; 20 exact-"
                             "duplicate files in the Aliph class removed "
                             "before splitting (1,489 unique images used), "
                             "so duplicates cannot leak across splits.",
            "images_per_class": {slugs[i]: int(counts[i])
                                 for i in range(len(slugs))},
        },
        "split": {
            "method": "stratified by class, seeded shuffle (seed=42), "
                      "70% train / 15% val / 15% test",
            "train": len(train), "val": len(val), "test": len(test),
            "signer_independent": False,
            "signer_note": "No signer metadata is provided with this "
                           "dataset, so a signer-independent split is "
                           "not possible; the same signers/recording "
                           "conditions may appear in train and test.",
        },
        "checkpoint_epoch": checkpoint.get("epoch"),
        "best_val_accuracy": checkpoint.get("val_accuracy"),
        "test": metrics,
        "onnx_verification": verification,
        "honest_limits": [
            "Small dataset (~40 images/class, 37 classes); held-out "
            "accuracy has wide confidence intervals per class.",
            "Not signer-independent (no signer metadata): real-world "
            "accuracy on unseen signers, cameras, lighting and "
            "backgrounds will very likely be lower.",
            "Static alphabet only: this model does not recognise "
            "dynamic/word-level PSL signs.",
            "Trained from scratch (no ImageNet pretraining); a "
            "pretrained backbone would likely improve generalisation.",
        ],
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False))
    print(f"test accuracy={metrics['accuracy']:.4f} "
          f"macro_f1={metrics['macro_f1']:.4f} n={metrics['num_samples']}")
    print(f"wrote artifacts to {output_dir}")


if __name__ == "__main__":
    main()
