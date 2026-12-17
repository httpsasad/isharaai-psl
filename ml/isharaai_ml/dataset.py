"""Sequence-dataset helpers.

``split_by_signer`` is for future real datasets that carry signer ids
(signer-independent evaluation). ``LandmarkDataset`` wraps preprocessed
(30, 126) sequences for PyTorch. The synthetic samples it can wrap are
unit-test fixtures only -- shipped models train on real PSL data
(see train_alphabet.py / train_sequence.py).
"""
from __future__ import annotations

import numpy as np

from .features import preprocess_sequence
from .synthetic import Sample

TRAIN_SIGNERS = list(range(0, 7))
VAL_SIGNERS = [7, 8]
TEST_SIGNERS = [9, 10, 11]


def split_by_signer(samples: list[Sample],
                    train_signers=TRAIN_SIGNERS,
                    val_signers=VAL_SIGNERS,
                    test_signers=TEST_SIGNERS):
    """Partition samples by signer id; raises on overlap / unknown signers."""
    groups = {"train": set(train_signers), "val": set(val_signers),
              "test": set(test_signers)}
    seen: set[int] = set()
    for name, ids in groups.items():
        overlap = seen & ids
        if overlap:
            raise ValueError(f"signer(s) {sorted(overlap)} in multiple splits ({name})")
        seen |= ids
    splits = {name: [] for name in groups}
    for sample in samples:
        for name, ids in groups.items():
            if sample.signer_id in ids:
                splits[name].append(sample)
                break
        else:
            raise ValueError(f"sample signer_id {sample.signer_id} in no split")
    return splits["train"], splits["val"], splits["test"]


def samples_to_arrays(samples: list[Sample]):
    """Return (X float32 [N, 30, 126] preprocessed, y int64 [N])."""
    X = np.stack([preprocess_sequence(s.sequence) for s in samples])
    y = np.array([s.label_index for s in samples], dtype=np.int64)
    return X.astype(np.float32), y


try:
    import torch
    from torch.utils.data import Dataset

    class LandmarkDataset(Dataset):
        """PyTorch dataset of preprocessed (30, 126) landmark sequences."""

        def __init__(self, samples: list[Sample]):
            self.X, self.y = samples_to_arrays(samples)

        def __len__(self) -> int:
            return len(self.y)

        def __getitem__(self, idx: int):
            return torch.from_numpy(self.X[idx]), int(self.y[idx])

except ImportError:  # torch not installed: arrays/splits above still usable
    LandmarkDataset = None  # type: ignore[assignment]
