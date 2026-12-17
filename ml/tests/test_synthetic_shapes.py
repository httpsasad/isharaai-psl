"""Synthetic sequences are used ONLY for shape/determinism tests here."""
import numpy as np

from isharaai_ml.features import FRAME_DIM, preprocess_sequence
from isharaai_ml.synthetic import generate_dataset, generate_sample


def test_generate_sample_shape_and_missing_hand():
    sample = generate_sample(class_index=0, signer_id=0, rep=0, seed=42)
    assert sample.sequence.ndim == 2
    assert sample.sequence.shape[1] == FRAME_DIM
    assert preprocess_sequence(sample.sequence).shape == (30, 126)


def test_generate_sample_deterministic_with_seed():
    a = generate_sample(3, 1, 0, seed=7).sequence
    b = generate_sample(3, 1, 0, seed=7).sequence
    assert np.array_equal(a, b)
    c = generate_sample(3, 1, 0, seed=8).sequence
    assert a.shape != c.shape or not np.array_equal(a, c)


def test_tiny_dataset_counts():
    samples = generate_dataset(seed=1, num_signers=2, samples_per_signer=1,
                               num_classes=3)
    assert len(samples) == 6
    assert {s.label_index for s in samples} == {0, 1, 2}
