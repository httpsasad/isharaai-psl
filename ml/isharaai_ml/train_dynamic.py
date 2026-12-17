"""Train the dynamic-sign LSTM on the REAL HF word-level PSL dataset.

Writes artifacts/isharaai_dynamic.{onnx,pt}, isharaai_dynamic_labels.json,
isharaai_dynamic_metrics.json, isharaai_dynamic_confusion_matrix.csv and
dynamic_model.json (input contract). Stratified split by sample; the
dataset has no signer metadata, so this is NOT signer-independent and
the same signer/session conditions may appear in train and test.

Usage:
    python -m isharaai_ml.train_dynamic \
        --zip data/dynamic_psl_hf/PakistanSignLanguageDatasetV2.zip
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

from .dynamic_data import PROVENANCE, load_dynamic_zip
from .export_onnx import export_onnx, verify_onnx
from .features import FRAME_DIM, SEQ_LEN
from .metrics import compute_metrics, write_confusion_csv
from .model import IsharaLSTM
from .train_sequence import predict, stratified_indices

ML_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default=str(ML_ROOT / "artifacts"))
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.set_num_threads(4)
    cache = Path(args.zip).with_suffix(".npz")
    if cache.exists():
        data = np.load(cache, allow_pickle=True)
        X, y = data["X"], data["y"]
        class_names = list(data["class_names"])
        stats = json.loads(str(data["stats"]))
        print(f"loaded cached arrays {X.shape} from {cache}")
    else:
        X, y, class_names, stats = load_dynamic_zip(args.zip)
        np.savez_compressed(cache, X=X, y=y, class_names=class_names,
                            stats=json.dumps(stats))
        print(f"built arrays {X.shape}, {len(class_names)} classes; "
              f"cached to {cache}")
    print("dataset stats:", {k: v for k, v in stats.items()
                             if k != "samples_per_class"})

    train_idx, val_idx, test_idx = stratified_indices(y, args.seed)
    print(f"train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")
    model = IsharaLSTM(num_classes=len(class_names))
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=1e-4)
    steps = math.ceil(len(train_idx) / args.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=args.lr, total_steps=args.epochs * steps,
        pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    best_val, start = -1.0, time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = train_idx[np.random.permutation(len(train_idx))]
        for i in range(0, len(order), args.batch_size):
            idx = order[i:i + args.batch_size]
            xb = torch.from_numpy(X[idx])
            # Landmark jitter + random frame dropout augmentation.
            xb = xb + torch.randn_like(xb) * 0.005
            drop = torch.rand(len(idx), SEQ_LEN, 1) < 0.05
            xb = xb.masked_fill(drop, 0.0)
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
                        "seed": args.seed},
                       output_dir / "isharaai_dynamic.pt")

    checkpoint = torch.load(output_dir / "isharaai_dynamic.pt",
                            map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    metrics = compute_metrics(y[test_idx], predict(model, X[test_idx]),
                              class_names)
    confusion = metrics.pop("confusion_matrix")
    onnx_path = export_onnx(model, torch.zeros(1, SEQ_LEN, FRAME_DIM),
                            output_dir / "isharaai_dynamic.onnx")
    verification = verify_onnx(onnx_path, model, X[test_idx[:1]])
    assert verification["argmax_match"]
    (output_dir / "isharaai_dynamic_labels.json").write_text(
        json.dumps(class_names, indent=2))
    write_confusion_csv(output_dir / "isharaai_dynamic_confusion_matrix.csv",
                        class_names, confusion)
    (output_dir / "dynamic_model.json").write_text(json.dumps({
        "model": "isharaai_dynamic.onnx",
        "task": "dynamic word-level Pakistan Sign Language classification",
        "architecture": "LSTM (input 126, hidden 128, 2 layers) + linear head",
        "input": {"name": "input", "shape": ["batch", SEQ_LEN, FRAME_DIM],
                  "dtype": "float32",
                  "preprocessing": "30 frames uniformly sampled across the "
                                   "sign; each frame 126 floats "
                                   "(2 hands x 21 landmarks x xyz, missing "
                                   "hand = zeros); x/y of present hands "
                                   "recentred by -0.5 (features.normalize_sequence)"},
        "output": {"name": "logits",
                   "shape": ["batch", len(class_names)], "dtype": "float32"},
        "labels": class_names,
        "dataset": PROVENANCE,
    }, indent=2))
    report = {
        "model": "isharaai_dynamic",
        "dataset": {**PROVENANCE, **stats},
        "split": {"method": "stratified by class, seed=42, "
                            "70% train / 15% val / 15% test",
                  "train": int(len(train_idx)), "val": int(len(val_idx)),
                  "test": int(len(test_idx)),
                  "signer_independent": False,
                  "signer_note": "No signer metadata in this dataset; "
                                 "same signers/sessions may appear in "
                                 "train and test, so test accuracy is "
                                 "an upper bound for unseen signers."},
        "checkpoint_epoch": checkpoint.get("epoch"),
        "best_val_accuracy": best_val,
        "test": metrics,
        "onnx_verification": verification,
        "honest_limits": [
            "Not signer-independent (no signer metadata).",
            "Community/FYP-collected dataset; label quality and signer "
            "diversity are as published by its authors.",
            "Vocabulary is the dataset's 70 word classes, not the "
            "50-sign contract list in labels.json (overlap is partial).",
        ],
    }
    (output_dir / "isharaai_dynamic_metrics.json").write_text(
        json.dumps(report, indent=2))
    print(f"test accuracy={metrics['accuracy']:.4f} "
          f"macro_f1={metrics['macro_f1']:.4f} n={metrics['num_samples']}")
    print("ONNX verification:", verification)


if __name__ == "__main__":
    main()
