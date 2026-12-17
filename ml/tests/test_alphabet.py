import numpy as np
import pytest
from PIL import Image

from isharaai_ml.alphabet import (ALPHABET_CLASSES, IMAGE_SIZE,
                                  discover_alphabet_dataset,
                                  load_image_tensor, stratified_split)


def test_alphabet_classes_37_unique():
    assert len(ALPHABET_CLASSES) == 37
    assert len({c["slug"] for c in ALPHABET_CLASSES}) == 37
    assert ALPHABET_CLASSES[0]["slug"] == "aliph"
    assert ALPHABET_CLASSES[-1]["slug"] == "bari-yeh"


def _make_fake_dataset(root, per_class=10):
    for cls in ALPHABET_CLASSES:
        folder = root / "PSL" / f"{cls['roman']} {cls['urdu']}"
        folder.mkdir(parents=True)
        for i in range(per_class):
            Image.fromarray(
                np.full((20, 20, 3), i * 20, dtype=np.uint8)
            ).save(folder / f"img_{i}.png")


def test_discover_and_stratified_split(tmp_path):
    _make_fake_dataset(tmp_path, per_class=10)
    samples = discover_alphabet_dataset(tmp_path)
    assert len(samples) == 370
    train, val, test = stratified_split(samples, seed=42)
    # 10/class -> test 2 (round 1.5), val 2, train 6 per class.
    assert (len(train), len(val), len(test)) == (222, 74, 74)
    paths = [s.path for s in train + val + test]
    assert len(set(paths)) == 370  # no leakage between splits


def test_discover_missing_class_raises(tmp_path):
    (tmp_path / "PSL").mkdir()
    with pytest.raises(ValueError, match="could not find"):
        discover_alphabet_dataset(tmp_path)


def test_load_image_tensor_preprocessing(tmp_path):
    path = tmp_path / "x.png"
    Image.fromarray(np.full((40, 30, 3), 255, dtype=np.uint8)).save(path)
    tensor = load_image_tensor(path)
    assert tensor.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
    assert tensor.dtype == np.float32
    # White pixel: (1 - mean) / std per channel.
    assert tensor[0, 0, 0] == pytest.approx((1 - 0.485) / 0.229, abs=1e-5)
