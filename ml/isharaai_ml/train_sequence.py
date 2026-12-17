"""Train the dynamic-sign LSTM on a REAL landmark-sequence dataset.

Pipeline-ready for real data laid out as one folder per class, each
sample a ``.npy`` array of shape (T, 126) (2 hands x 21 landmarks x
xyz; see features.py), e.g. exported MediaPipe hand landmarks:

    data_root/<class_name>/<sample>.npy

Class names are taken from folder names (sorted). Stratified
train/val/test split by sample; signer-independent only if the data
layout encodes signers, which this generic loader does not assume --
state that limit wherever metrics are reported.

There is deliberately NO synthetic-data training path here: synthetic
sequences exist only for unit-test shapes (synthetic.py).

Usage:
    python -m isharaai_ml.train_sequence --data-root data/dynamic_psl \
        --epochs 60 --output-prefix artifacts/isharaai_dynamic
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .features import FRAME_DIM, preprocess_sequence
from .metrics import compute_metrics, write_confusion_csv
from .model import IsharaLSTM

ML_ROOT = Path(__file__).resolve().parent.parent


def load_sequence_dataset(root: str | Path):
    """Return (X [N,30,126] float32, y [N], class_names) from .npy folders."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(
            f"sequence dataset root {root} does not exist. Provide a real "
            "landmark-sequence dataset (class folders of (T,126) .npy "
            "files); see README for the dynamic PSL dataset used here.")
    class_dirs = sorted(p for p in root.iterdir() if p.is_dir())
    if len(class_dirs) < 2:
        raise ValueError(f"expected >=2 class folders under {root}")
    sequences, labels = [], []
    for idx, class_dir in enumerate(class_dirs):
        files = sorted(class_dir.glob("*.npy"))
        if not files:
            raise ValueError(f"no .npy samples in {class_dir}")
        for f in files:
            arr = np.load(f)
            if arr.ndim != 2 or arr.shape[1] != FRAME_DIM:
                raise ValueError(
                    f"{f}: expected (T,{FRAME_DIM}), got {arr.shape}")
            sequences.append(preprocess_sequence(arr.astype(np.float32)))
            labels.append(idx)
    return (np.stack(sequences).astype(np.float32),
            np.array(labels, dtype=np.int64),
            [p.name for p in class_dirs])


def stratified_indices(y: np.ndarray, seed: int = 42,
                       val_fraction: float = 0.15,
                       test_fraction: float = 0.15):
    rng = np.random.default_rng(seed)
    train, val, test = [], [], []
    for cls in sorted(set(y.tolist())):
        idx = np.where(y == cls)[0]
        idx = idx[rng.permutation(len(idx))]
        n_test = max(1, round(len(idx) * test_fraction))
        n_val = max(1, round(len(idx) * val_fraction))
        test.extend(idx[:n_test]); val.extend(idx[n_test:n_test + n_val])
        train.extend(idx[n_test + n_val:])
    return np.array(train), np.array(val), np.array(test)


@torch.no_grad()
def predict(model, X, batch_size=256):
    model.eval()
    return np.concatenate([
        model(torch.from_numpy(X[i:i + batch_size])).argmax(1).numpy()
        for i in range(0, len(X), batch_size)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-prefix",
                        default=str(ML_ROOT / "artifacts" / "isharaai_dynamic"))
    args = parser.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.set_num_threads(4)
    X, y, class_names = load_sequence_dataset(args.data_root)
    train_idx, val_idx, test_idx = stratified_indices(y, args.seed)
    print(f"real sequence dataset: {len(y)} samples, {len(class_names)} "
          f"classes; train={len(train_idx)} val={len(val_idx)} "
          f"test={len(test_idx)}")

    model = IsharaLSTM(num_classes=len(class_names))
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=1e-4)
    steps = math.ceil(len(train_idx) / args.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=args.lr, total_steps=args.epochs * steps,
        pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    best_val, start = -1.0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = train_idx[np.random.permutation(len(train_idx))]
        for i in range(0, len(order), args.batch_size):
            idx = order[i:i + args.batch_size]
            xb = torch.from_numpy(X[idx]) + \
                torch.randn(len(idx), X.shape[1], X.shape[2]) * 0.005
            optimiser.zero_grad()
            loss = loss_fn(model(xb), torch.from_numpy(y[idx]))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step(); scheduler.step()
        val_acc = float((predict(model, X[val_idx]) == y[val_idx]).mean())
        print(f"epoch {epoch}/{args.epochs} val_acc={val_acc:.4f} "
              f"({time.time()-start:.0f}s)", flush=True)
        if val_acc > best_val:
            best_val = val_acc
            torch.save({"state_dict": model.state_dict(),
                        "config": model.config(), "classes": class_names,
                        "epoch": epoch, "val_accuracy": val_acc,
                        "seed": args.seed}, str(prefix) + ".pt")

    checkpoint = torch.load(str(prefix) + ".pt", map_location="cpu",
                            weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    metrics = compute_metrics(y[test_idx], predict(model, X[test_idx]),
                              class_names)
    confusion = metrics.pop("confusion_matrix")
    from .export_onnx import export_onnx, verify_onnx
    onnx_path = export_onnx(model, torch.zeros(1, 30, FRAME_DIM),
                            str(prefix) + ".onnx")
    verification = verify_onnx(onnx_path, model, X[test_idx[:1]])
    Path(str(prefix) + "_labels.json").write_text(
        json.dumps(class_names, indent=2))
    write_confusion_csv(str(prefix) + "_confusion_matrix.csv",
                        class_names, confusion)
    report = {"classes": class_names, "num_samples": int(len(y)),
              "split": {"train": int(len(train_idx)),
                        "val": int(len(val_idx)),
                        "test": int(len(test_idx)),
                        "method": "stratified by class, seed=42",
                        "signer_independent": False},
              "best_val_accuracy": best_val, "test": metrics,
              "onnx_verification": verification}
    Path(str(prefix) + "_metrics.json").write_text(json.dumps(report, indent=2))
    print(f"test accuracy={metrics['accuracy']:.4f} "
          f"macro_f1={metrics['macro_f1']:.4f}; ONNX {verification}")


if __name__ == "__main__":
    main()
