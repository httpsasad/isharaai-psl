"""Static PSL Urdu-alphabet image classification (REAL dataset).

Dataset: Imran et al., Mendeley Data DOI 10.17632/y9svrbh27n.1
(CC BY 4.0) -- 37 Urdu-letter hand-configuration classes, ~40 webcam
images per class. See README.md for provenance and download steps.
The dataset itself lives in ml/data/ and is NOT committed to git.

Preprocessing contract for isharaai_alphabet.onnx:
  input  float32 [batch, 3, 96, 96], RGB, resized to 96x96,
         scaled to [0, 1], then normalised with ImageNet mean/std
         (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]).
  output float32 [batch, 37] logits, class order = ALPHABET_CLASSES.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np

IMAGE_SIZE = 96
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

# 37 classes in Urdu alphabetical order: (slug, romanised folder name, Urdu letter)
ALPHABET_CLASSES: list[dict] = [
    {"slug": "aliph", "roman": "Aliph", "urdu": "ا"},
    {"slug": "bay", "roman": "Bay", "urdu": "ب"},
    {"slug": "pay", "roman": "Pay", "urdu": "پ"},
    {"slug": "tay", "roman": "Tay", "urdu": "ت"},
    {"slug": "tey", "roman": "Tey", "urdu": "ٹ"},
    {"slug": "thay", "roman": "Thay", "urdu": "ث"},
    {"slug": "jeem", "roman": "Jeem", "urdu": "ج"},
    {"slug": "chay", "roman": "Chay", "urdu": "چ"},
    {"slug": "hey", "roman": "hey", "urdu": "ح"},
    {"slug": "khay", "roman": "Khay", "urdu": "خ"},
    {"slug": "daal", "roman": "Daal", "urdu": "د"},
    {"slug": "ddaal", "roman": "Daal", "urdu": "ڈ"},
    {"slug": "dhaal", "roman": "Dhaal", "urdu": "ذ"},
    {"slug": "ray", "roman": "Ray", "urdu": "ر"},
    {"slug": "rray", "roman": "aRay", "urdu": "ڑ"},
    {"slug": "zay", "roman": "Zay", "urdu": "ز"},
    {"slug": "djay", "roman": "Djay", "urdu": "ژ"},
    {"slug": "seen", "roman": "Seen", "urdu": "س"},
    {"slug": "sheen", "roman": "Sheen", "urdu": "ش"},
    {"slug": "suaad", "roman": "Suaad", "urdu": "ص"},
    {"slug": "dhuaad", "roman": "Dhuaad", "urdu": "ض"},
    {"slug": "toayn", "roman": "Toay'n", "urdu": "ط"},
    {"slug": "zoayn", "roman": "Zoay'n", "urdu": "ظ"},
    {"slug": "ain", "roman": "Ain", "urdu": "ع"},
    {"slug": "ghain", "roman": "Ghain", "urdu": "غ"},
    {"slug": "fay", "roman": "Fay", "urdu": "ف"},
    {"slug": "quaaf", "roman": "Quaaf", "urdu": "ق"},
    {"slug": "kaaf", "roman": "Kaaf", "urdu": "ک"},
    {"slug": "gaaf", "roman": "Gaaf", "urdu": "گ"},
    {"slug": "laam", "roman": "Laam", "urdu": "ل"},
    {"slug": "meem", "roman": "Meem", "urdu": "م"},
    {"slug": "noon", "roman": "Noon", "urdu": "ن"},
    {"slug": "vao", "roman": "Vao", "urdu": "و"},
    {"slug": "hay", "roman": "Hay", "urdu": "ہ"},
    {"slug": "hamza", "roman": "Hamza", "urdu": "ء"},
    {"slug": "chhoti-yeh", "roman": "Chhoti yeh", "urdu": "ی"},
    {"slug": "bari-yeh", "roman": "Bari yeh", "urdu": "ے"},
]
assert len(ALPHABET_CLASSES) == 37


def _clean(text: str) -> str:
    """Strip zero-width / bidi marks that appear in some folder names."""
    return "".join(
        ch for ch in unicodedata.normalize("NFC", text)
        if unicodedata.category(ch) != "Cf"
    ).strip()


@dataclass
class AlphabetSample:
    path: Path
    label_index: int


def discover_alphabet_dataset(root: str | Path) -> list[AlphabetSample]:
    """Find class folders under ``root`` (searching one level of nesting).

    A class folder is a directory whose name contains the romanised name
    and Urdu letter of a known class, e.g. ``PSL/Aliph ا/A_0.png``.
    Raises if any of the 37 classes is missing -- never silently trains
    on a partial label set.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(
            f"dataset root {root} does not exist; download it first "
            "(see ml/README.md / isharaai_ml.download_dataset)"
        )
    # Candidate class dirs: root itself's children and grandchildren.
    candidates: list[Path] = []
    for child in sorted(root.iterdir()):
        if child.is_dir():
            candidates.append(child)
            candidates.extend(sorted(p for p in child.iterdir() if p.is_dir()))

    samples: list[AlphabetSample] = []
    found: dict[int, Path] = {}
    for idx, cls in enumerate(ALPHABET_CLASSES):
        for cand in candidates:
            name = _clean(cand.name)
            if _clean(cls["urdu"]) in name and \
                    name.lower().startswith(cls["roman"].lower()):
                images = sorted(
                    p for p in cand.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
                )
                if images:
                    found[idx] = cand
                    # Drop exact-duplicate files within a class (the
                    # Aliph folder ships 20 duplicates of ~19 unique
                    # images); duplicates across train/test would leak.
                    import hashlib
                    seen_hashes: set[str] = set()
                    for p in images:
                        digest = hashlib.md5(p.read_bytes()).hexdigest()
                        if digest in seen_hashes:
                            continue
                        seen_hashes.add(digest)
                        samples.append(AlphabetSample(p, idx))
                break
    missing = [ALPHABET_CLASSES[i]["slug"] for i in range(37) if i not in found]
    if missing:
        raise ValueError(
            f"could not find class folders for {missing} under {root}; "
            f"found {len(found)}/37 classes"
        )
    return samples


def stratified_split(samples: list[AlphabetSample], seed: int = 42,
                     val_fraction: float = 0.15, test_fraction: float = 0.15):
    """Stratified train/val/test split (per class, seeded shuffle).

    NOTE: the Mendeley dataset ships no signer metadata, so a
    signer-independent split is NOT possible; the same signers and
    recording conditions can appear in every split. Reported accuracy
    is therefore an upper bound on unseen-signer performance.
    """
    rng = np.random.default_rng(seed)
    by_class: dict[int, list[AlphabetSample]] = {}
    for s in samples:
        by_class.setdefault(s.label_index, []).append(s)
    train, val, test = [], [], []
    for idx in sorted(by_class):
        items = sorted(by_class[idx], key=lambda s: s.path.name)
        order = rng.permutation(len(items))
        items = [items[i] for i in order]
        n_test = max(1, round(len(items) * test_fraction))
        n_val = max(1, round(len(items) * val_fraction))
        test.extend(items[:n_test])
        val.extend(items[n_test:n_test + n_val])
        train.extend(items[n_test + n_val:])
    return train, val, test


def load_image_tensor(path: str | Path, size: int = IMAGE_SIZE) -> np.ndarray:
    """Load one image as float32 CHW array, resized and normalised."""
    from PIL import Image

    with Image.open(path) as img:
        img = img.convert("RGB").resize((size, size), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - np.array(MEAN, dtype=np.float32)) / np.array(STD, dtype=np.float32)
    return np.ascontiguousarray(arr.transpose(2, 0, 1), dtype=np.float32)


def load_samples_array(samples: list[AlphabetSample],
                       size: int = IMAGE_SIZE):
    """Return (X float32 [N,3,size,size], y int64 [N]) for a sample list."""
    X = np.stack([load_image_tensor(s.path, size) for s in samples])
    y = np.array([s.label_index for s in samples], dtype=np.int64)
    return X, y


def slugify_folder(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", _clean(name).lower()).strip("-")
