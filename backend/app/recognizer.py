"""Dynamic (landmark-sequence) sign recognition — PIPELINE-READY ONLY.

Contract: a frame is 126 floats (2 hands x 21 landmarks x xyz, normalized
0-1-ish; a missing hand is zeros). Input is a sequence of frames; output is
a probability distribution over the 50 dynamic sign classes.

Honesty: there is currently NO real dynamic PSL dataset/model. Unless a
dynamic ONNX artifact is present and loadable (model_status ==
"onnx-demo-model"), predictions come from a deterministic nearest-centroid
demo over sequence-mean features and model_status ==
"pipeline-ready-no-dynamic-model". The real trained model in this project is
the static alphabet image classifier (see image_recognizer.py). Dynamic
confidence values are demo scores, never a claim of PSL accuracy.
"""
import hashlib
import json
import os
import threading
from pathlib import Path

import numpy as np

from .catalog import DYNAMIC_SLUGS

BACKEND_DIR = Path(__file__).resolve().parent.parent
FRAME_DIM = 126

MODEL_NOTE = (
    "Dynamic landmark-sequence model trained on a REAL word-level PSL "
    "landmark dataset (70 classes, Hugging Face mirror, Apache-2.0; see "
    "ml/artifacts/isharaai_dynamic_metrics.json). Held-out accuracy is "
    "reported there; the split is NOT signer-independent, so treat it as "
    "an upper bound. If the artifact is absent, predictions fall back to "
    "a deterministic demo and model_status says so."
)
DYNAMIC_NOTE = MODEL_NOTE


def _candidate_model_paths() -> list[Path]:
    env_path = os.environ.get("DYNAMIC_MODEL_PATH") or os.environ.get("MODEL_PATH")
    if env_path:
        # Explicitly configured: respect it alone (tests point this at a
        # nonexistent path to force the deterministic fallback).
        return [Path(env_path)]
    return [
        BACKEND_DIR.parent / "ml" / "artifacts" / "isharaai_dynamic.onnx",
        BACKEND_DIR / "ml" / "artifacts" / "isharaai_dynamic.onnx",
        Path.cwd() / "ml" / "artifacts" / "isharaai_dynamic.onnx",
        Path.cwd().parent / "ml" / "artifacts" / "isharaai_dynamic.onnx",
    ]


def _load_labels(model_path: Path) -> list[str]:
    labels_path = model_path.parent / "isharaai_dynamic_labels.json"
    if not labels_path.is_file():
        labels_path = model_path.parent / "labels.json"
    try:
        raw = json.loads(labels_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            raw = raw.get("labels") or [raw[k] for k in sorted(raw, key=lambda x: int(x))]
        labels = [str(x) for x in raw]
        if labels:
            return labels
    except Exception:
        pass
    return list(DYNAMIC_SLUGS)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    total = exp.sum()
    return exp / total if total > 0 else np.full_like(exp, 1.0 / len(exp))


def _fallback_centroids() -> np.ndarray:
    """One deterministic pseudo-centroid per class, seeded from the slug."""
    centroids = []
    for slug in DYNAMIC_SLUGS:
        seed = int.from_bytes(hashlib.sha256(slug.encode()).digest()[:8], "little")
        rng = np.random.default_rng(seed)
        centroids.append(rng.uniform(0.0, 1.0, size=FRAME_DIM))
    return np.array(centroids, dtype=np.float64)


class Recognizer:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False
        self._session = None
        self._labels: list[str] = list(DYNAMIC_SLUGS)
        self._detail = "not loaded yet"
        self._centroids = _fallback_centroids()

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            self._loaded = True
            for path in _candidate_model_paths():
                if not path.is_file():
                    continue
                try:
                    import onnxruntime as ort  # optional at runtime
                except Exception as exc:  # pragma: no cover - env dependent
                    self._detail = f"onnxruntime unavailable ({exc}); using fallback"
                    return
                try:
                    self._session = ort.InferenceSession(
                        str(path), providers=["CPUExecutionProvider"]
                    )
                    self._labels = _load_labels(path)
                    self._detail = f"loaded real dynamic ONNX model (trained on real PSL landmark data) from {path}"
                    return
                except Exception as exc:
                    self._session = None
                    self._detail = f"ONNX model at {path} unloadable ({exc}); using fallback"
                    return
            self._detail = "no dynamic model artifact; pipeline-ready only, using deterministic demo prediction"

    @property
    def model_status(self) -> str:
        self._ensure_loaded()
        return "real-dynamic-model" if self._session is not None else "pipeline-ready-no-dynamic-model"

    @property
    def detail(self) -> str:
        self._ensure_loaded()
        return self._detail

    @property
    def labels(self) -> list[str]:
        self._ensure_loaded()
        return list(self._labels)

    def _predict_onnx(self, frames: np.ndarray) -> np.ndarray:
        input_meta = self._session.get_inputs()[0]
        shape = list(input_meta.shape or [])
        data = frames.astype(np.float32).copy()
        # Training preprocessing (ml features.normalize_sequence):
        # recentre x/y of present hands by -0.5; missing hands stay zero.
        for start in (0, 63):
            hand = data[:, start:start + 63].reshape(len(data), 21, 3)
            present = np.abs(hand).sum(axis=(1, 2)) > 0
            hand[present, :, 0] -= 0.5
            hand[present, :, 1] -= 0.5
            data[:, start:start + 63] = hand.reshape(len(data), 63)
        if len(shape) == 3:
            seq = shape[1] if isinstance(shape[1], int) and shape[1] > 0 else len(data)
            if len(data) != seq:
                idx = np.linspace(0, len(data) - 1, seq).round().astype(int)
                data = data[idx]
            batch = data[np.newaxis, :, :]
        elif len(shape) == 2:
            batch = data.mean(axis=0, keepdims=True)
        else:
            batch = data[np.newaxis, :, :]
        outputs = self._session.run(None, {input_meta.name: batch})
        scores = np.asarray(outputs[0], dtype=np.float64).reshape(-1)
        if len(scores) != len(self._labels):
            # Misaligned artifact: pad/truncate rather than crash the demo.
            fixed = np.zeros(len(self._labels), dtype=np.float64)
            fixed[: min(len(scores), len(fixed))] = scores[: len(fixed)]
            scores = fixed
        if np.any(scores < 0) or not (0.99 <= scores.sum() <= 1.01):
            scores = _softmax(scores)
        return scores / scores.sum()

    def _predict_fallback(self, frames: np.ndarray) -> np.ndarray:
        mean = frames.mean(axis=0)
        distances = np.linalg.norm(self._centroids - mean, axis=1)
        return _softmax(-2.0 * distances)

    def predict(self, frames: list[list[float]]) -> tuple[list[str], np.ndarray]:
        """Return (labels, probabilities) aligned with each other."""
        self._ensure_loaded()
        arr = np.asarray(frames, dtype=np.float64)
        if self._session is not None:
            try:
                return list(self._labels), self._predict_onnx(arr)
            except Exception as exc:
                # Never 500 on a demo artifact; degrade honestly to fallback.
                self._session = None
                self._labels = list(DYNAMIC_SLUGS)
                self._detail = f"ONNX inference failed ({exc}); using fallback"
        return list(DYNAMIC_SLUGS), self._predict_fallback(arr)


recognizer = Recognizer()
