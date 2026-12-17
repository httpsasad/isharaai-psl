"""Static PSL alphabet image recognition (the real trained model).

Loads ``ml/artifacts/isharaai_alphabet.onnx`` + ``alphabet_model.json``
(labels + preprocessing) produced by the ML agent from a real PSL alphabet
image dataset, and runs inference via onnxruntime with Pillow preprocessing
exactly as documented in that JSON.

Expected alphabet_model.json schema (parser also tolerates common variants):
{
  "labels": ["ا", "ب", ...]                      // Urdu chars, slugs, names,
                                                  // or [{"slug","letter","name"}]
  "input_size": [224, 224],                       // [width, height] or int
  "preprocessing": {
    "resize": [224, 224],
    "color_mode": "RGB",                          // or "L" grayscale
    "layout": "NCHW",                             // or "NHWC"
    "scale": 0.00392156862745098,                 // multiply pixels by this
    "mean": [0.485, 0.456, 0.406],               // optional, after scaling
    "std": [0.229, 0.224, 0.225],                // optional
    "normalize": "imagenet" | "0-1" | "-1-1" | "mean-std"  // optional shorthand
  },
  "dataset": "...", "provenance": "...", "metrics": {...}   // surfaced as-is
}

If the artifact is absent/unloadable the recognizer reports
model_status == "fallback-demo" and the API returns an honest 503 instead of
faking a prediction. No accuracy is claimed beyond the metadata JSON.
"""
import io
import json
import os
import threading
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from .catalog import build_catalog

BACKEND_DIR = Path(__file__).resolve().parent.parent

ALPHABET_NOTE = (
    "Static PSL alphabet image classifier trained by the ML agent on a real "
    "PSL alphabet image dataset; dataset provenance and any metrics are as "
    "documented in ml/artifacts/alphabet_model.json. The backend makes no "
    "accuracy claim beyond that metadata."
)
ALPHABET_UNAVAILABLE_NOTE = (
    "Alphabet model artifact not available yet (expected "
    "ml/artifacts/isharaai_alphabet.onnx + alphabet_model.json). No "
    "prediction is faked in its absence."
)

_ALPHABET_BY_CHAR = {}
_ALPHABET_BY_SLUG = {}
_ALPHABET_BY_NAME = {}
for _sign in build_catalog():
    if _sign["category"] == "alphabet":
        _ALPHABET_BY_CHAR[_sign["urdu"]] = _sign
        _ALPHABET_BY_SLUG[_sign["slug"]] = _sign
        _ALPHABET_BY_NAME[_sign["english"].lower()] = _sign
        _ALPHABET_BY_NAME[_sign["roman_urdu"].lower()] = _sign


class InvalidImageError(ValueError):
    pass


class ModelUnavailableError(RuntimeError):
    pass


def label_to_sign(label) -> dict:
    """Map a metadata label (char / slug / name / dict) to catalog info."""
    if isinstance(label, dict):
        slug = label.get("slug") or label.get("letter_slug")
        letter = label.get("letter") or label.get("urdu") or label.get("char")
        name = label.get("name") or label.get("letter_name") or label.get("english")
        if slug and slug in _ALPHABET_BY_SLUG:
            base = dict(_ALPHABET_BY_SLUG[slug])
        elif letter and letter in _ALPHABET_BY_CHAR:
            base = dict(_ALPHABET_BY_CHAR[letter])
        elif name and str(name).lower() in _ALPHABET_BY_NAME:
            base = dict(_ALPHABET_BY_NAME[str(name).lower()])
        else:
            base = {"slug": slug or str(letter or name or "unknown"),
                    "english": name or str(letter or slug or "unknown"),
                    "urdu": letter or str(name or slug or "?")}
        if letter:
            base["urdu"] = letter
        if name:
            base["english"] = name
        if slug:
            base["slug"] = slug
        return base
    text = str(label).strip()
    if text in _ALPHABET_BY_CHAR:
        return dict(_ALPHABET_BY_CHAR[text])
    if text in _ALPHABET_BY_SLUG:
        return dict(_ALPHABET_BY_SLUG[text])
    if text.lower() in _ALPHABET_BY_NAME:
        return dict(_ALPHABET_BY_NAME[text.lower()])
    if f"letter-{text.lower()}" in _ALPHABET_BY_SLUG:
        return dict(_ALPHABET_BY_SLUG[f"letter-{text.lower()}"])
    return {"slug": text, "english": text, "urdu": text}


def parse_metadata(raw: dict) -> dict:
    """Normalize alphabet_model.json variants into one config dict."""
    if not isinstance(raw, dict):
        raw = {"labels": raw}
    labels = raw.get("labels") or raw.get("classes") or raw.get("label_names") or []
    if isinstance(labels, dict):
        labels = [labels[k] for k in sorted(labels, key=lambda x: int(x))]
    pre = raw.get("preprocessing") or raw.get("preprocess") or {}
    if not isinstance(pre, dict):
        pre = {}

    _inp = raw.get("input") if isinstance(raw.get("input"), dict) else {}
    _shape = _inp.get("shape") or []
    _shape_size = [int(_shape[3]), int(_shape[2])] if len(_shape) == 4 and all(isinstance(x, int) for x in _shape[2:]) else None
    size = (pre.get("resize") or pre.get("input_size") or pre.get("image_size")
            or raw.get("input_size") or raw.get("image_size")
            or raw.get("resize") or _shape_size or [224, 224])
    if isinstance(size, (int, float)):
        width = height = int(size)
    else:
        # Convention in this project: [width, height]. Square sizes (the
        # overwhelmingly common case) are unaffected by the ordering.
        width, height = int(size[0]), int(size[1]) if len(size) > 1 else int(size[0])

    color_mode = str(pre.get("color_mode") or raw.get("color_mode") or "RGB").upper()
    if color_mode in ("GRAYSCALE", "GREYSCALE", "GRAY", "GREY"):
        color_mode = "L"
    layout = str(pre.get("layout") or pre.get("data_format")
                 or raw.get("layout") or "NCHW").upper()

    normalize = str(pre.get("normalize") or pre.get("normalization") or "").lower()
    mean = pre.get("mean", raw.get("mean", _inp.get("mean")))
    std = pre.get("std", raw.get("std", _inp.get("std")))
    scale = pre.get("scale", raw.get("scale"))
    if normalize == "imagenet":
        if mean is None:
            mean = [0.485, 0.456, 0.406]
        if std is None:
            std = [0.229, 0.224, 0.225]
        if scale is None:
            scale = 1.0 / 255.0
    elif normalize in ("0-1", "zero-one", "scale255"):
        if scale is None:
            scale = 1.0 / 255.0
    elif normalize in ("-1-1", "minus-one-one"):
        if scale is None:
            scale = 1.0 / 127.5
        if mean is None:
            mean = [1.0, 1.0, 1.0] if color_mode == "RGB" else [1.0]
    elif normalize in ("mean-std", "mean_std", "standardize"):
        if scale is None:
            scale = 1.0 / 255.0
    if scale is None:
        # Default assumption when metadata is silent: pixels scaled to 0-1
        # (mean/std, if given, are then in 0-1 space as with ImageNet stats).
        scale = 1.0 / 255.0

    provenance = {
        key: raw[key]
        for key in ("dataset", "dataset_name", "provenance", "source",
                    "accuracy", "test_accuracy", "val_accuracy", "metrics",
                    "trained_on", "num_classes", "architecture", "model_name")
        if key in raw
    }
    return {
        "labels": list(labels),
        "width": width,
        "height": height,
        "color_mode": color_mode,
        "layout": layout,
        "scale": float(scale),
        "mean": mean,
        "std": std,
        "provenance": provenance,
        "raw": raw,
    }


def preprocess_image(image_bytes: bytes, config: dict) -> np.ndarray:
    """Decode + resize + normalize an image into a float32 model batch."""
    if not image_bytes:
        raise InvalidImageError("empty file")
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            img.load()
            converted = img.convert(config["color_mode"])
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError(f"not a valid image file: {exc}") from exc
    resized = converted.resize(
        (config["width"], config["height"]), Image.BILINEAR
    )
    arr = np.asarray(resized, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[:, :, np.newaxis]
    arr = arr * np.float32(config["scale"])
    if config.get("mean") is not None:
        arr = arr - np.asarray(config["mean"], dtype=np.float32)
    if config.get("std") is not None:
        arr = arr / np.asarray(config["std"], dtype=np.float32)
    if config["layout"] == "NCHW":
        arr = np.transpose(arr, (2, 0, 1))
    return np.ascontiguousarray(arr[np.newaxis, :, :, :], dtype=np.float32)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    total = exp.sum()
    return exp / total if total > 0 else np.full_like(exp, 1.0 / len(exp))


def _candidate_paths() -> list[tuple[Path, Path]]:
    env_model = os.environ.get("ALPHABET_MODEL_PATH")
    if env_model:
        model = Path(env_model)
        env_meta = os.environ.get("ALPHABET_METADATA_PATH")
        meta = Path(env_meta) if env_meta else model.parent / "alphabet_model.json"
        return [(model, meta)]
    bases = [
        BACKEND_DIR.parent / "ml" / "artifacts",
        BACKEND_DIR / "ml" / "artifacts",
        Path.cwd() / "ml" / "artifacts",
        Path.cwd().parent / "ml" / "artifacts",
    ]
    return [(b / "isharaai_alphabet.onnx", b / "alphabet_model.json") for b in bases]


class AlphabetRecognizer:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False
        self._session = None
        self._config: dict | None = None
        self._detail = "not loaded yet"

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            self._loaded = True
            for model_path, meta_path in _candidate_paths():
                if not model_path.is_file():
                    continue
                try:
                    import onnxruntime as ort  # optional at runtime
                except Exception as exc:
                    self._detail = f"onnxruntime unavailable ({exc})"
                    return
                try:
                    raw_meta = {}
                    if meta_path.is_file():
                        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    config = parse_metadata(raw_meta)
                    session = ort.InferenceSession(
                        str(model_path), providers=["CPUExecutionProvider"]
                    )
                    # Reconcile config with the model's declared input shape
                    # when metadata was silent about size/layout/channels.
                    shape = list(session.get_inputs()[0].shape or [])
                    if not raw_meta and len(shape) == 4:
                        if shape[1] in (1, 3):
                            config["layout"] = "NCHW"
                            config["color_mode"] = "L" if shape[1] == 1 else "RGB"
                            if isinstance(shape[2], int) and shape[2] > 0:
                                config["height"] = shape[2]
                            if isinstance(shape[3], int) and shape[3] > 0:
                                config["width"] = shape[3]
                        elif shape[3] in (1, 3):
                            config["layout"] = "NHWC"
                            config["color_mode"] = "L" if shape[3] == 1 else "RGB"
                            if isinstance(shape[1], int) and shape[1] > 0:
                                config["height"] = shape[1]
                            if isinstance(shape[2], int) and shape[2] > 0:
                                config["width"] = shape[2]
                    if not config["labels"]:
                        self._detail = (
                            f"model found at {model_path} but alphabet_model.json "
                            "has no labels; refusing to guess label order"
                        )
                        return
                    self._session = session
                    self._config = config
                    self._detail = f"loaded alphabet model from {model_path}"
                    return
                except Exception as exc:
                    self._session = None
                    self._config = None
                    self._detail = f"alphabet model at {model_path} unloadable ({exc})"
                    return
            self._detail = ALPHABET_UNAVAILABLE_NOTE

    @property
    def model_status(self) -> str:
        self._ensure_loaded()
        return "real-alphabet-model" if self._session is not None else "fallback-demo"

    @property
    def available(self) -> bool:
        self._ensure_loaded()
        return self._session is not None

    @property
    def detail(self) -> str:
        self._ensure_loaded()
        return self._detail

    @property
    def config(self) -> dict | None:
        self._ensure_loaded()
        return self._config

    @property
    def labels(self) -> list:
        config = self.config
        return list(config["labels"]) if config else []

    def predict(self, image_bytes: bytes) -> dict:
        """Return prediction dict, or raise InvalidImageError /
        ModelUnavailableError. Image validity is checked even when the
        model is absent so bad uploads still get a 400, not a 503."""
        # Validate the image first (with default config if model absent).
        config = self.config or parse_metadata({})
        batch = preprocess_image(image_bytes, config)  # may raise InvalidImageError
        if self._session is None or self._config is None:
            raise ModelUnavailableError(self._detail)
        input_name = self._session.get_inputs()[0].name
        outputs = self._session.run(None, {input_name: batch})
        scores = np.asarray(outputs[0], dtype=np.float64).reshape(-1)
        labels = self._config["labels"]
        if len(scores) != len(labels):
            fixed = np.zeros(len(labels), dtype=np.float64)
            fixed[: min(len(scores), len(fixed))] = scores[: len(fixed)]
            scores = fixed
        if np.any(scores < 0) or not (0.99 <= scores.sum() <= 1.01):
            scores = _softmax(scores)
        probs = scores / scores.sum()
        ranked = sorted(zip(labels, probs), key=lambda p: p[1], reverse=True)
        top3 = []
        for label, prob in ranked[:3]:
            info = label_to_sign(label)
            top3.append({
                "letter": info["urdu"],
                "slug": info["slug"],
                "letter_name": info["english"],
                "confidence": round(float(prob), 6),
            })
        best = top3[0]
        return {
            "predicted_letter": best["letter"],
            "letter_name": best["letter_name"],
            "slug": best["slug"],
            "letter_slug": best["slug"],
            "confidence": best["confidence"],
            "top3": top3,
            "model_status": "real-alphabet-model",
            "is_demo_prediction": False,
        }


alphabet_recognizer = AlphabetRecognizer()
