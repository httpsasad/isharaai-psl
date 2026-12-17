"""Train the static PSL alphabet CNN on the REAL Mendeley dataset.

Usage:
    python -m isharaai_ml.train_alphabet \
        --data-root data/mendeley_psl_alphabet/extracted --epochs 70

Saves the best-validation checkpoint to artifacts/isharaai_alphabet.pt
(and a training-history JSON). Test data is never touched here; see
evaluate_alphabet.py. Stratified split, seed 42 -- no signer metadata
exists in this dataset, so the split is NOT signer-independent.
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
import torch.nn.functional as F

from .alphabet import (ALPHABET_CLASSES, discover_alphabet_dataset,
                       load_samples_array, stratified_split)
from .alphabet_model import AlphabetCNN

ML_ROOT = Path(__file__).resolve().parent.parent


def augment_batch(x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Per-sample affine (rotate/scale/translate) + photometric jitter.

    No horizontal flip: mirroring can change a sign's meaning.
    """
    n = x.shape[0]
    angle = (torch.rand(n, generator=generator) - 0.5) * math.radians(24)
    scale = 0.88 + torch.rand(n, generator=generator) * 0.24
    tx = (torch.rand(n, generator=generator) - 0.5) * 0.16
    ty = (torch.rand(n, generator=generator) - 0.5) * 0.16
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0], theta[:, 0, 1], theta[:, 0, 2] = cos, -sin, tx
    theta[:, 1, 0], theta[:, 1, 1], theta[:, 1, 2] = sin, cos, ty
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    # Brightness/contrast jitter per sample (normalised space).
    gain = 0.85 + torch.rand(n, 1, 1, 1, generator=generator) * 0.3
    bias = (torch.rand(n, 1, 1, 1, generator=generator) - 0.5) * 0.2
    x = x * gain + bias
    x = x + torch.randn(x.shape, generator=generator) * 0.03
    # Random erasing: one small rectangle per sample.
    _, _, h, w = x.shape
    for i in range(n):
        if torch.rand((), generator=generator) < 0.25:
            eh, ew = int(h * 0.18), int(w * 0.18)
            top = int(torch.randint(0, h - eh, (), generator=generator))
            left = int(torch.randint(0, w - ew, (), generator=generator))
            x[i, :, top:top + eh, left:left + ew] = 0.0
    return x


@torch.no_grad()
def accuracy(model: nn.Module, X: np.ndarray, y: np.ndarray,
             batch_size: int = 128) -> float:
    model.eval()
    correct = 0
    for i in range(0, len(y), batch_size):
        xb = torch.from_numpy(X[i:i + batch_size])
        correct += int((model(xb).argmax(1).numpy() == y[i:i + batch_size]).sum())
    return correct / len(y)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default=str(ML_ROOT / "artifacts"))
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(4)
    generator = torch.Generator().manual_seed(args.seed)

    samples = discover_alphabet_dataset(args.data_root)
    train, val, test = stratified_split(samples, seed=args.seed)
    print(f"dataset: {len(samples)} images, {len(ALPHABET_CLASSES)} classes; "
          f"train={len(train)} val={len(val)} test={len(test)} (test untouched)")
    X_train, y_train = load_samples_array(train)
    X_val, y_val = load_samples_array(val)

    model = AlphabetCNN(num_classes=len(ALPHABET_CLASSES))
    print(f"model params: {sum(p.numel() for p in model.parameters()):,}")
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=5e-4)
    steps_per_epoch = math.ceil(len(y_train) / args.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=args.lr,
        total_steps=args.epochs * steps_per_epoch, pct_start=0.1)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_val, history = -1.0, []
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = np.random.permutation(len(y_train))
        epoch_loss, seen = 0.0, 0
        for i in range(0, len(order), args.batch_size):
            idx = order[i:i + args.batch_size]
            xb = augment_batch(torch.from_numpy(X_train[idx]), generator)
            yb = torch.from_numpy(y_train[idx])
            # Mixup (alpha=0.2) on half the batches.
            if torch.rand((), generator=generator) < 0.5:
                lam = float(np.random.beta(0.2, 0.2))
                perm = torch.randperm(len(idx), generator=generator)
                xb = lam * xb + (1 - lam) * xb[perm]
                optimiser.zero_grad()
                logits = model(xb)
                loss = lam * loss_fn(logits, yb) + \
                    (1 - lam) * loss_fn(logits, yb[perm])
            else:
                optimiser.zero_grad()
                loss = loss_fn(model(xb), yb)
            loss.backward()
            optimiser.step()
            scheduler.step()
            epoch_loss += float(loss) * len(idx)
            seen += len(idx)
        val_acc = accuracy(model, X_val, y_val)
        train_acc = accuracy(model, X_train[:512], y_train[:512])
        history.append({"epoch": epoch, "loss": epoch_loss / seen,
                        "train_acc_subset": train_acc, "val_acc": val_acc})
        print(f"epoch {epoch:3d}/{args.epochs} loss={epoch_loss/seen:.4f} "
              f"train_acc(512)={train_acc:.4f} val_acc={val_acc:.4f} "
              f"({time.time()-start:.0f}s)", flush=True)
        if val_acc > best_val:
            best_val = val_acc
            torch.save({
                "state_dict": model.state_dict(),
                "config": model.config(),
                "classes": ALPHABET_CLASSES,
                "epoch": epoch,
                "val_accuracy": val_acc,
                "seed": args.seed,
                "split": {"train": len(train), "val": len(val),
                          "test": len(test), "stratified": True,
                          "signer_independent": False},
            }, output_dir / "isharaai_alphabet.pt")
        (output_dir / "alphabet_training_history.json").write_text(
            json.dumps({"best_val_accuracy": best_val, "history": history},
                       indent=2))
    print(f"done. best val accuracy = {best_val:.4f} "
          f"in {time.time()-start:.0f}s")


if __name__ == "__main__":
    main()
