"""Landmark feature contract and (optional) MediaPipe extraction for IsharaAI.

Shared contract (backend / frontend / mobile / ml):
  * One frame  = 126 floats = 2 hands x 21 landmarks x (x, y, z), normalised.
  * Slot 0 = left hand, slot 1 = right hand (as reported by MediaPipe;
    note MediaPipe handedness assumes a mirrored/selfie image).
  * A missing / undetected hand is all zeros (63 zeros).
  * A sequence = a list of frames of variable length; the model input is
    padded / truncated to SEQ_LEN = 30 frames.

Coordinates are image-normalised (x, y roughly in [0, 1], y down; z is
MediaPipe's relative depth). ``normalize_sequence`` recentres x/y of
*present* hands around 0, leaving missing hands exactly zero, and is the
single transform applied both in training and in prediction.
"""
from __future__ import annotations

import numpy as np

NUM_HANDS = 2
LANDMARKS_PER_HAND = 21
COORDS = 3
FRAME_DIM = NUM_HANDS * LANDMARKS_PER_HAND * COORDS  # 126
SEQ_LEN = 30
NUM_CLASSES = 50

# The 50 dynamic sign classes, in the exact contract order.
LABELS: list[str] = [
    "hello", "thank-you", "please", "sorry", "yes", "no", "goodbye",
    "welcome", "mother", "father", "brother", "sister", "friend", "baby",
    "water", "food", "tea", "hungry", "thirsty", "home", "school", "work",
    "money", "phone", "book", "time", "today", "tomorrow", "happy", "sad",
    "pain", "sick", "tired", "good", "bad", "help", "hospital", "doctor",
    "police", "danger", "stop", "emergency", "one", "two", "three", "come",
    "go", "sit", "stand", "wait",
]
assert len(LABELS) == NUM_CLASSES
LABEL_TO_INDEX = {label: i for i, label in enumerate(LABELS)}


class MediaPipeNotAvailable(RuntimeError):
    """Raised when MediaPipe landmark extraction cannot be used here.

    This is raised honestly instead of faking extraction: either the
    ``mediapipe`` package is not installed / fails to import in this
    environment, or the installed build exposes only the Tasks API
    (which additionally needs a ``hand_landmarker.task`` model file).
    """


def validate_frame(frame) -> np.ndarray:
    """Return ``frame`` as a float32 array of shape (126,), or raise."""
    arr = np.asarray(frame, dtype=np.float32)
    if arr.shape != (FRAME_DIM,):
        raise ValueError(f"frame must have shape ({FRAME_DIM},), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("frame contains non-finite values")
    return arr


def validate_sequence(sequence) -> np.ndarray:
    """Return ``sequence`` as a float32 array of shape (T, 126), T >= 1."""
    arr = np.asarray(sequence, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != FRAME_DIM or arr.shape[0] < 1:
        raise ValueError(
            f"sequence must have shape (T, {FRAME_DIM}) with T >= 1, got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("sequence contains non-finite values")
    return arr


def hand_present(frame: np.ndarray, hand: int) -> bool:
    """True if hand slot ``hand`` (0=left, 1=right) is not all zeros."""
    sl = slice(hand * 63, (hand + 1) * 63)
    return bool(np.any(frame[sl] != 0.0))


def normalize_frame(frame) -> np.ndarray:
    """Recentre x/y of present hands to ~[-0.5, 0.5]; zeros stay zero.

    z is passed through unchanged. The trajectory of the wrists is kept
    (no wrist-centring), because hand position/movement carries meaning
    in dynamic signs.
    """
    arr = validate_frame(frame).reshape(NUM_HANDS, LANDMARKS_PER_HAND, COORDS).copy()
    for h in range(NUM_HANDS):
        if np.any(arr[h] != 0.0):
            arr[h, :, 0] -= 0.5
            arr[h, :, 1] -= 0.5
    return arr.reshape(FRAME_DIM)


def normalize_sequence(sequence) -> np.ndarray:
    """Apply :func:`normalize_frame` to every frame of a (T, 126) sequence."""
    arr = validate_sequence(sequence)
    return np.stack([normalize_frame(f) for f in arr])


def pad_or_truncate(sequence, seq_len: int = SEQ_LEN) -> np.ndarray:
    """Pad (zeros, at the end) or truncate (first ``seq_len``) to (seq_len, 126)."""
    arr = validate_sequence(sequence)
    if arr.shape[0] >= seq_len:
        return arr[:seq_len].copy()
    out = np.zeros((seq_len, FRAME_DIM), dtype=np.float32)
    out[: arr.shape[0]] = arr
    return out


def preprocess_sequence(sequence, seq_len: int = SEQ_LEN) -> np.ndarray:
    """Full model-input transform: normalize, then pad/truncate to 30 frames."""
    return pad_or_truncate(normalize_sequence(sequence), seq_len)


def resample_sequence(sequence, seq_len: int = SEQ_LEN) -> np.ndarray:
    """Uniformly resample a (T,126) sequence to (seq_len,126) frames.

    Used for dynamic-sign inference/training where the sign may span
    more than 30 captured frames: uniform sampling preserves the whole
    sign, unlike truncation. Shorter sequences are zero-padded.
    """
    arr = validate_sequence(sequence)
    if arr.shape[0] < seq_len:
        return pad_or_truncate(arr, seq_len)
    idx = np.linspace(0, arr.shape[0] - 1, seq_len).round().astype(int)
    return arr[idx]


# ---------------------------------------------------------------------------
# MediaPipe extraction (real implementation when mediapipe is usable)
# ---------------------------------------------------------------------------

_hands_solution = None  # lazily-created mediapipe Hands object


def _get_hands():
    global _hands_solution
    if _hands_solution is not None:
        return _hands_solution
    try:
        import mediapipe as mp
    except Exception as exc:  # ImportError or native-lib load failure
        raise MediaPipeNotAvailable(
            "mediapipe is not installed or failed to import in this "
            f"environment ({exc!r}). Install it (pip install mediapipe) "
            "or send pre-extracted 126-float landmark frames instead."
        ) from exc
    solutions = getattr(mp, "solutions", None)
    if solutions is None or not hasattr(solutions, "hands"):
        raise MediaPipeNotAvailable(
            f"mediapipe {getattr(mp, '__version__', '?')} is installed but "
            "exposes no mp.solutions.hands (Tasks-only build). Extraction "
            "then needs the MediaPipe Tasks HandLandmarker plus a "
            "hand_landmarker.task model file, which is not bundled here."
        )
    _hands_solution = solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return _hands_solution


def mediapipe_status() -> dict:
    """Report whether real MediaPipe extraction is usable, without faking it."""
    try:
        import mediapipe as mp
    except Exception as exc:
        return {"available": False, "version": None, "detail": repr(exc)}
    has_solutions = hasattr(getattr(mp, "solutions", None), "hands")
    return {
        "available": bool(has_solutions),
        "version": getattr(mp, "__version__", None),
        "detail": (
            "mp.solutions.hands available"
            if has_solutions
            else "installed but no mp.solutions.hands (Tasks-only build)"
        ),
    }


def extract_landmarks(frame_bgr) -> np.ndarray:
    """Extract a 126-float landmark frame from a BGR image (HxWx3 uint8).

    Slot 0 = left hand, slot 1 = right hand; undetected hands are zeros.
    Raises :class:`MediaPipeNotAvailable` if MediaPipe cannot be used in
    this environment -- extraction is never faked.
    """
    hands = _get_hands()
    img = np.asarray(frame_bgr)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"frame_bgr must be HxWx3, got shape {img.shape}")
    rgb = np.ascontiguousarray(img[:, :, ::-1])  # BGR -> RGB
    result = hands.process(rgb)
    out = np.zeros((NUM_HANDS, LANDMARKS_PER_HAND, COORDS), dtype=np.float32)
    if result.multi_hand_landmarks:
        handedness = result.multi_handedness or []
        for i, hand_landmarks in enumerate(result.multi_hand_landmarks):
            label = None
            if i < len(handedness) and handedness[i].classification:
                label = handedness[i].classification[0].label  # "Left"/"Right"
            slot = 0 if label == "Left" else 1 if label == "Right" else i
            if slot >= NUM_HANDS or np.any(out[slot] != 0.0):
                # Fall back to the first free slot on duplicate labels.
                free = [s for s in range(NUM_HANDS) if not np.any(out[s] != 0.0)]
                if not free:
                    continue
                slot = free[0]
            for j, lm in enumerate(hand_landmarks.landmark[:LANDMARKS_PER_HAND]):
                out[slot, j] = (lm.x, lm.y, lm.z)
    return out.reshape(FRAME_DIM)
