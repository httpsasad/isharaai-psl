"""Loader for the REAL dynamic word-level PSL landmark dataset.

Source: Hugging Face ``mohibkhansherwani/DynamicWordLevelPakistanSignLanguageDataset``
(Apache-2.0), file ``PakistanSignLanguageDatasetV2.zip`` -- MediaPipe
hand-landmark sequences (60 frames x 126 floats = 2 hands x 21 x xyz)
recorded via laptop / mobile / webcam. Also on Kaggle as
``mohib123456/dynamic-word-level-pakistan-sign-language-dataset``
(Kaggle download needs an account/API token, so the HF mirror is used).

Cleaning: junk/calibration classes (``s``, ``bird``, ``test2``,
``test_word``, ``left_hand``) and classes with <30 samples are dropped,
leaving 70 word classes. Each 60-frame sequence is uniformly resampled
to the model's 30 frames (spanning the whole sign), then normalised
with features.normalize_sequence.
"""
from __future__ import annotations

import collections
import io
import zipfile
from pathlib import Path

import numpy as np

from .features import FRAME_DIM, normalize_sequence, resample_sequence

EXCLUDED_CLASSES = {"s", "bird", "test2", "test_word", "left_hand"}
MIN_SAMPLES_PER_CLASS = 30

PROVENANCE = {
    "name": "Dynamic Word Level Pakistan Sign Language (PSL) Dataset "
            "(SignSpeak FYP, COMSATS University Islamabad, Abbottabad)",
    "source_url": "https://huggingface.co/datasets/"
                  "mohibkhansherwani/DynamicWordLevelPakistanSignLanguageDataset",
    "file": "PakistanSignLanguageDatasetV2.zip",
    "licence": "Apache License 2.0",
    "type": "real MediaPipe hand-landmark sequences (60 frames x 126), "
            "recorded on laptop/mobile/webcam; NOT synthetic",
    "kaggle_note": "Also published on Kaggle; Kaggle downloads require "
                   "an account/API token, so the public HF mirror of "
                   "the same dataset was used.",
}


def load_dynamic_zip(zip_path: str | Path):
    """Return (X [N,30,126], y [N], class_names, stats dict)."""
    zip_path = Path(zip_path)
    if not zip_path.exists():
        raise FileNotFoundError(
            f"{zip_path} not found; download PakistanSignLanguageDatasetV2.zip "
            f"from {PROVENANCE['source_url']} into ml/data/dynamic_psl_hf/")
    with zipfile.ZipFile(zip_path) as zf:
        groups: dict[tuple, list[str]] = collections.defaultdict(list)
        for name in zf.namelist():
            parts = name.split("/")
            # <root>/<source>/<class>/<sample_id>/<frame>.npy
            if len(parts) >= 5 and parts[4].endswith(".npy"):
                groups[(parts[1], parts[2], parts[3])].append(name)

        per_class = collections.Counter(cls for _, cls, _ in groups)
        class_names = sorted(
            cls for cls, count in per_class.items()
            if cls not in EXCLUDED_CLASSES
            and count >= MIN_SAMPLES_PER_CLASS)
        class_index = {c: i for i, c in enumerate(class_names)}

        sequences, labels = [], []
        left_present = right_present = total_frames = 0
        skipped_short = 0
        for (source, cls, sample_id), files in sorted(groups.items()):
            if cls not in class_index:
                continue
            files = sorted(files,
                           key=lambda n: int(n.rsplit("/", 1)[-1][:-4]))
            if len(files) < 10:  # truncated/corrupt recordings
                skipped_short += 1
                continue
            seq = np.stack([np.load(io.BytesIO(zf.read(f)))
                            for f in files]).astype(np.float32)
            if seq.ndim != 2 or seq.shape[1] != FRAME_DIM:
                skipped_short += 1
                continue
            left_present += int(np.any(seq[:, :63] != 0, axis=1).sum())
            right_present += int(np.any(seq[:, 63:] != 0, axis=1).sum())
            total_frames += len(seq)
            sequences.append(normalize_sequence(resample_sequence(seq)))
            labels.append(class_index[cls])

    X = np.stack(sequences).astype(np.float32)
    y = np.array(labels, dtype=np.int64)
    stats = {
        "num_samples_used": int(len(y)),
        "num_classes": len(class_names),
        "samples_per_class": {c: int((y == i).sum())
                              for i, c in enumerate(class_names)},
        "excluded_classes": sorted(EXCLUDED_CLASSES),
        "skipped_short_or_bad_samples": skipped_short,
        "left_hand_present_frame_fraction":
            left_present / max(total_frames, 1),
        "right_hand_present_frame_fraction":
            right_present / max(total_frames, 1),
    }
    return X, y, class_names, stats
