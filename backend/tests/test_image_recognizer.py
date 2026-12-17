"""Unit tests for alphabet metadata parsing + Pillow preprocessing."""
import io

import numpy as np
import pytest
from PIL import Image

from app.image_recognizer import (
    InvalidImageError,
    label_to_sign,
    parse_metadata,
    preprocess_image,
)


def png_bytes(color=(255, 0, 0), size=(10, 20)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_parse_metadata_full_schema():
    config = parse_metadata({
        "labels": ["ا", "ب"],
        "input_size": [224, 224],
        "preprocessing": {
            "color_mode": "RGB", "layout": "NCHW",
            "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
            "scale": 1 / 255,
        },
        "dataset": "example-dataset",
        "test_accuracy": 0.9,
    })
    assert config["labels"] == ["ا", "ب"]
    assert (config["width"], config["height"]) == (224, 224)
    assert config["mean"] == [0.485, 0.456, 0.406]
    assert config["provenance"]["dataset"] == "example-dataset"
    assert config["provenance"]["test_accuracy"] == 0.9


def test_parse_metadata_variants():
    # int size + normalize shorthand + dict labels
    config = parse_metadata({
        "labels": {"0": "letter-alif", "1": "letter-bay"},
        "image_size": 128,
        "preprocessing": {"normalize": "imagenet", "color_mode": "grayscale",
                          "layout": "NHWC"},
    })
    assert config["labels"] == ["letter-alif", "letter-bay"]
    assert (config["width"], config["height"]) == (128, 128)
    assert config["color_mode"] == "L"
    assert config["layout"] == "NHWC"
    assert config["mean"] == [0.485, 0.456, 0.406]


def test_preprocess_nchw_shape_and_scaling():
    config = parse_metadata({
        "labels": ["ا"],
        "input_size": [32, 32],
        "preprocessing": {"color_mode": "RGB", "layout": "NCHW", "scale": 1 / 255},
    })
    batch = preprocess_image(png_bytes(color=(255, 0, 0)), config)
    assert batch.shape == (1, 3, 32, 32)
    assert batch.dtype == np.float32
    assert batch[0, 0].max() == pytest.approx(1.0, abs=0.01)  # red channel
    assert batch[0, 1].max() == pytest.approx(0.0, abs=0.01)  # green channel


def test_preprocess_nhwc_grayscale_mean_std():
    config = parse_metadata({
        "labels": ["ا"],
        "input_size": [16, 16],
        "preprocessing": {"color_mode": "L", "layout": "NHWC",
                          "scale": 1 / 255, "mean": [0.5], "std": [0.5]},
    })
    batch = preprocess_image(png_bytes(color=(255, 255, 255)), config)
    assert batch.shape == (1, 16, 16, 1)
    assert batch.max() == pytest.approx(1.0, abs=0.01)  # (1 - 0.5) / 0.5


def test_preprocess_invalid_bytes():
    config = parse_metadata({"labels": ["ا"]})
    with pytest.raises(InvalidImageError):
        preprocess_image(b"definitely not an image", config)
    with pytest.raises(InvalidImageError):
        preprocess_image(b"", config)


def test_label_to_sign_mappings():
    assert label_to_sign("ا")["slug"] == "letter-alif"
    assert label_to_sign("letter-bay")["urdu"] == "ب"
    assert label_to_sign("Jeem")["slug"] == "letter-jeem"
    assert label_to_sign({"slug": "letter-pay", "letter": "پ"})["english"] == "Pay"
    unknown = label_to_sign("something-else")
    assert unknown["slug"] == "something-else"
