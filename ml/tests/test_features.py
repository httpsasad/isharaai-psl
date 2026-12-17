import numpy as np
import pytest

from isharaai_ml.features import (FRAME_DIM, LABELS, SEQ_LEN,
                                  MediaPipeNotAvailable, extract_landmarks,
                                  mediapipe_status, normalize_frame,
                                  pad_or_truncate, preprocess_sequence, resample_sequence,
                                  validate_frame)

EXPECTED_50 = (
    "hello thank-you please sorry yes no goodbye welcome mother father "
    "brother sister friend baby water food tea hungry thirsty home school "
    "work money phone book time today tomorrow happy sad pain sick tired "
    "good bad help hospital doctor police danger stop emergency one two "
    "three come go sit stand wait"
).split()


def test_dynamic_labels_exact_contract_order():
    assert LABELS == EXPECTED_50
    assert len(LABELS) == 50


def test_validate_frame_shape():
    assert validate_frame(np.zeros(FRAME_DIM)).shape == (126,)
    with pytest.raises(ValueError):
        validate_frame(np.zeros(125))


def test_normalize_missing_hand_stays_zero():
    frame = np.zeros(FRAME_DIM, dtype=np.float32)
    frame[63:] = 0.5  # right hand present at centre
    out = normalize_frame(frame)
    assert np.all(out[:63] == 0.0)
    assert np.allclose(out[63:66], [0.0, 0.0, 0.5])


def test_pad_and_truncate_to_30():
    short = np.ones((10, FRAME_DIM), dtype=np.float32)
    padded = pad_or_truncate(short)
    assert padded.shape == (SEQ_LEN, FRAME_DIM)
    assert np.all(padded[10:] == 0.0)
    long = np.ones((45, FRAME_DIM), dtype=np.float32)
    assert pad_or_truncate(long).shape == (SEQ_LEN, FRAME_DIM)


def test_preprocess_sequence_shape():
    seq = np.random.default_rng(0).random((17, FRAME_DIM)).astype(np.float32)
    assert preprocess_sequence(seq).shape == (30, 126)


def test_extract_landmarks_honest_when_mediapipe_unusable():
    status = mediapipe_status()
    if status["available"]:
        out = extract_landmarks(np.zeros((64, 64, 3), dtype=np.uint8))
        assert out.shape == (FRAME_DIM,)  # blank frame -> no hands -> zeros
    else:
        with pytest.raises(MediaPipeNotAvailable):
            extract_landmarks(np.zeros((64, 64, 3), dtype=np.uint8))


def test_resample_sequence_uniform_to_30():
    seq = np.arange(60 * FRAME_DIM, dtype=np.float32).reshape(60, FRAME_DIM)
    out = resample_sequence(seq)
    assert out.shape == (30, 126)
    assert np.array_equal(out[0], seq[0])
    assert np.array_equal(out[-1], seq[-1])
    short = resample_sequence(seq[:10])
    assert short.shape == (30, 126)
    assert np.all(short[10:] == 0.0)
