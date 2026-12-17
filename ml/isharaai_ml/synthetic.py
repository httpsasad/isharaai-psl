"""TEST-ONLY tiny synthetic landmark sequences -- NOT training data.

The shipped IsharaAI models are trained on REAL Pakistan Sign Language
datasets only. This module exists solely so unit tests can check
sequence shapes / padding / model forward passes without a dataset
download. Never train a reported model on this data and never report
metrics computed on it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import FRAME_DIM, LABELS, NUM_CLASSES

DATASET_TYPE = "synthetic-demo"
DISCLAIMER = (
    "SYNTHETIC DEMO DATA: procedurally generated landmark sequences, "
    "not real Pakistan Sign Language recordings. Metrics computed on "
    "this data do NOT measure real PSL recognition performance."
)

NUM_SIGNERS = 12
SAMPLES_PER_SIGNER = 5  # 12 signers x 5 = 60 samples per class
LEFT_DOMINANT_SIGNERS = {2, 8, 10}  # one in each of train/val/test


@dataclass(frozen=True)
class SignerStyle:
    signer_id: int
    scale: float        # hand-size / amplitude multiplier
    offset: tuple       # (dx, dy, dz) position offset
    speed: float        # >1 = faster = shorter sequence
    jitter: float       # per-landmark gaussian noise sigma
    left_dominant: bool


@dataclass
class Sample:
    sequence: np.ndarray  # (T, 126) float32, variable T, raw (un-normalised)
    label_index: int
    signer_id: int

    @property
    def label(self) -> str:
        return LABELS[self.label_index]


def signer_style(signer_id: int, seed: int = 42) -> SignerStyle:
    rng = np.random.default_rng(seed * 100_003 + signer_id)
    return SignerStyle(
        signer_id=signer_id,
        scale=float(rng.uniform(0.85, 1.15)),
        offset=(float(rng.uniform(-0.04, 0.04)),
                float(rng.uniform(-0.04, 0.04)),
                float(rng.uniform(-0.02, 0.02))),
        speed=float(rng.uniform(0.8, 1.25)),
        jitter=float(rng.uniform(0.002, 0.006)),
        left_dominant=signer_id in LEFT_DOMINANT_SIGNERS,
    )


@dataclass(frozen=True)
class ClassPrototype:
    mode: int            # 0 = one-handed, 1 = mirrored two-hand, 2 = support hand
    center: tuple        # dominant wrist centre (x, y, z)
    amplitude: tuple     # trajectory amplitude per axis
    frequency: tuple     # oscillation cycles per sequence per axis
    phase: tuple
    drift: tuple         # start->end wrist displacement
    curl_base: tuple     # per-finger base curl in [0, 1] (thumb..pinky)
    curl_amp: float
    curl_freq: float
    orientation: float   # hand rotation in image plane (radians)
    orientation_amp: float
    hand_scale: float


def class_prototype(class_index: int) -> ClassPrototype:
    """Deterministic per-class motion prototype (stable across dataset seeds)."""
    rng = np.random.default_rng(1_000 + class_index)
    return ClassPrototype(
        mode=int(class_index % 3),
        center=(float(rng.uniform(0.38, 0.62)),
                float(rng.uniform(0.38, 0.62)),
                float(rng.uniform(-0.04, 0.08))),
        amplitude=(float(rng.uniform(0.04, 0.15)),
                   float(rng.uniform(0.04, 0.15)),
                   float(rng.uniform(0.01, 0.06))),
        frequency=tuple(float(rng.choice([0.5, 1.0, 1.5, 2.0, 2.5, 3.0]))
                        for _ in range(3)),
        phase=tuple(float(rng.uniform(0, 2 * np.pi)) for _ in range(3)),
        drift=(float(rng.uniform(-0.14, 0.14)),
               float(rng.uniform(-0.14, 0.14)),
               float(rng.uniform(-0.04, 0.04))),
        curl_base=tuple(float(rng.uniform(0.0, 1.0)) for _ in range(5)),
        curl_amp=float(rng.uniform(0.05, 0.35)),
        curl_freq=float(rng.choice([0.5, 1.0, 1.5, 2.0])),
        orientation=float(rng.uniform(-0.7, 0.7)),
        orientation_amp=float(rng.uniform(0.0, 0.5)),
        hand_scale=float(rng.uniform(0.9, 1.1)),
    )


# Finger layout of a simple hand template (MediaPipe landmark ordering):
# 0 wrist; 1-4 thumb; 5-8 index; 9-12 middle; 13-16 ring; 17-20 pinky.
_FINGER_BASES = [(-0.030, -0.030), (-0.035, -0.085), (-0.012, -0.095),
                 (0.012, -0.090), (0.035, -0.075)]
_FINGER_DIRS = [(-0.65, -0.45), (-0.18, -1.0), (-0.03, -1.0),
                (0.10, -1.0), (0.24, -0.95)]
_SEGMENT_LENGTHS = [0.032, 0.028, 0.022]  # 3 segments -> 4 landmarks/finger
# MediaPipe: each finger has 4 landmarks, but the first is the base knuckle
# for fingers (5, 9, 13, 17) while thumb starts at CMC (1). We place the
# base landmark at _FINGER_BASES and then 3 segment steps.


def _hand_landmarks(wrist: np.ndarray, curls: np.ndarray,
                    orientation: float, scale: float) -> np.ndarray:
    """Build 21 landmarks around ``wrist`` given per-finger curl in [0, 1]."""
    pts = np.zeros((21, 3), dtype=np.float64)
    pts[0] = 0.0  # wrist at origin (local)
    cos_o, sin_o = np.cos(orientation), np.sin(orientation)
    for finger in range(5):
        base = np.array([_FINGER_BASES[finger][0], _FINGER_BASES[finger][1], 0.0])
        direction = np.array([_FINGER_DIRS[finger][0], _FINGER_DIRS[finger][1], 0.0])
        direction /= np.linalg.norm(direction)
        pos = base.copy()
        start = 1 + finger * 4
        pts[start] = pos
        curl = float(np.clip(curls[finger], 0.0, 1.0))
        for seg, length in enumerate(_SEGMENT_LENGTHS):
            # Curl bends each segment toward +z and back toward the palm (+y
            # for fingers, +x for the thumb): rotate direction progressively.
            bend = curl * (seg + 1) * 0.85
            step = direction * np.cos(bend) * length
            step[2] += np.sin(bend) * length
            if finger == 0:
                step[0] += curl * 0.012 * (seg + 1)
            pos = pos + step
            pts[start + 1 + seg] = pos
    # Rotate in the image plane and scale, then translate to the wrist.
    rotated = pts.copy()
    rotated[:, 0] = pts[:, 0] * cos_o - pts[:, 1] * sin_o
    rotated[:, 1] = pts[:, 0] * sin_o + pts[:, 1] * cos_o
    return wrist + rotated * scale


def _wrist_trajectory(proto: ClassPrototype, t: np.ndarray,
                      style: SignerStyle, phase_jitter: float) -> np.ndarray:
    center = np.array(proto.center) + np.array(style.offset)
    amp = np.array(proto.amplitude) * style.scale
    freq = np.array(proto.frequency)
    phase = np.array(proto.phase) + phase_jitter
    osc = amp * np.sin(2 * np.pi * np.outer(t, freq) + phase)
    drift = np.outer(t - 0.5, np.array(proto.drift))
    return center + osc + drift


def generate_sample(class_index: int, signer_id: int, rep: int,
                    seed: int = 42) -> Sample:
    """Generate one synthetic sequence for (class, signer, repetition)."""
    proto = class_prototype(class_index)
    style = signer_style(signer_id, seed)
    rng = np.random.default_rng(
        seed * 1_000_000 + signer_id * 10_000 + class_index * 100 + rep
    )
    length = int(np.clip(round(rng.uniform(26, 34) / style.speed), 18, 42))
    t = np.linspace(0.0, 1.0, length)
    phase_jitter = float(rng.uniform(-0.25, 0.25))
    amp_variation = float(rng.uniform(0.9, 1.1))

    wrist = _wrist_trajectory(proto, t, style, phase_jitter)
    wrist[:, 0] = 0.5 + (wrist[:, 0] - 0.5) * amp_variation
    wrist[:, 1] = 0.5 + (wrist[:, 1] - 0.5) * amp_variation

    curl_phase = rng.uniform(0, 2 * np.pi, size=5)
    frames = np.zeros((length, 2, 21, 3), dtype=np.float64)
    for i in range(length):
        curls = np.clip(
            np.array(proto.curl_base)
            + proto.curl_amp * np.sin(
                2 * np.pi * proto.curl_freq * t[i] + curl_phase),
            0.0, 1.0,
        )
        orientation = proto.orientation + proto.orientation_amp * np.sin(
            2 * np.pi * t[i] + phase_jitter)
        scale = proto.hand_scale * style.scale
        # Slot 1 = dominant (right) hand by default.
        frames[i, 1] = _hand_landmarks(wrist[i], curls, orientation, scale)
        if proto.mode == 1:  # mirrored two-hand sign: mirror about x=0.5
            frames[i, 0] = frames[i, 1].copy()
            frames[i, 0, :, 0] = 1.0 - frames[i, 1, :, 0]
        elif proto.mode == 2:  # support hand: near-static, offset below
            support_wrist = np.array([
                0.5 - (proto.center[0] - 0.5) + style.offset[0],
                min(0.85, proto.center[1] + 0.22) + style.offset[1],
                proto.center[2] + 0.03,
            ])
            support_wrist[0] += 0.015 * np.sin(2 * np.pi * t[i])
            frames[i, 0] = _hand_landmarks(
                support_wrist, np.clip(curls * 0.6, 0, 1),
                -orientation * 0.5, scale)
        # mode 0: one-handed -> slot 0 stays exactly zero (missing hand).

    # Jitter only present hands, so a missing hand remains exactly zero.
    for h in range(2):
        if np.any(frames[:, h] != 0.0):
            frames[:, h] += rng.normal(0.0, style.jitter, frames[:, h].shape)

    if style.left_dominant:
        frames = frames[:, ::-1].copy()  # swap hand slots
        present = np.any(frames != 0.0, axis=(2, 3))
        frames[..., 0] = np.where(present[:, :, None], 1.0 - frames[..., 0],
                                  frames[..., 0])

    frames[..., 0] = np.clip(frames[..., 0], -0.1, 1.1)
    frames[..., 1] = np.clip(frames[..., 1], -0.1, 1.1)
    # Clipping must not resurrect a missing hand: re-zero absent slots.
    # (Absent slots were 0.0, inside the clip range, so this is a safeguard.)
    sequence = frames.reshape(length, FRAME_DIM).astype(np.float32)
    return Sample(sequence=sequence, label_index=class_index,
                  signer_id=signer_id)


def generate_dataset(seed: int = 42, num_signers: int = NUM_SIGNERS,
                     samples_per_signer: int = SAMPLES_PER_SIGNER,
                     num_classes: int = NUM_CLASSES) -> list[Sample]:
    """Generate the full synthetic dataset: 50 classes x 12 signers x 5 reps
    = 3000 sequences by default. SYNTHETIC DEMO DATA -- see module docstring."""
    return [
        generate_sample(c, s, r, seed)
        for c in range(num_classes)
        for s in range(num_signers)
        for r in range(samples_per_signer)
    ]
