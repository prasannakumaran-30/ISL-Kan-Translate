"""Tests for the feature and mirroring code. Run: python -m pytest tests"""
from types import SimpleNamespace as NS

import numpy as np
import pytest

import features as F
from config import SEQ_LEN


def hand(x=0.5, y=0.5, scale=0.1):
    """A fake MediaPipe hand: 21 distinct points starting at the wrist (x, y)."""
    return NS(landmark=[NS(x=x + scale * (i % 5) / 4, y=y - scale * i / 20) for i in range(21)])


def results(*hands):
    """A fake MediaPipe result from (label, score, hand) tuples."""
    if not hands:
        return NS(multi_hand_landmarks=None, multi_handedness=None)
    return NS(multi_hand_landmarks=[h for _, _, h in hands],
              multi_handedness=[NS(classification=[NS(label=l, score=s)]) for l, s, _ in hands])


def random_clips(frame_dim, n=3):
    return np.random.default_rng(0).random((n, SEQ_LEN * frame_dim), dtype=np.float32)


@pytest.mark.parametrize("frame_dim", [F.SHAPE_DIM, F.FRAME_DIM])
def test_mirroring_twice_returns_the_original(frame_dim):
    X = random_clips(frame_dim)
    np.testing.assert_array_equal(F.mirror_clips(F.mirror_clips(X)), X)


def test_mirroring_swaps_hands_and_flips_only_x():
    X = random_clips(F.FRAME_DIM)
    before = X.reshape(len(X), SEQ_LEN, F.FRAME_DIM)
    after = F.mirror_clips(X).reshape(before.shape)
    flip_x = np.tile([-1, 1], 21)
    np.testing.assert_array_equal(after[..., :42], before[..., 42:84] * flip_x)
    np.testing.assert_array_equal(after[..., 42:84], before[..., :42] * flip_x)
    np.testing.assert_array_equal(after[..., 84:86], before[..., 86:88] * [-1, 1])
    np.testing.assert_array_equal(after[..., 86:88], before[..., 84:86] * [-1, 1])


def test_mirroring_does_not_change_its_input():
    X = random_clips(F.FRAME_DIM)
    copy = X.copy()
    F.mirror_clips(X)
    np.testing.assert_array_equal(X, copy)


def test_augment_doubles_the_data_and_keeps_labels():
    X, y = random_clips(F.FRAME_DIM), np.array(["A", "B", "C"])
    Xa, ya = F.augment(X, y)
    assert len(Xa) == 6
    assert list(ya) == ["A", "B", "C"] * 2


def test_hand_shape_ignores_position_and_size():
    near = F._normalize_hand(hand(0.2, 0.8, 0.1))
    far = F._normalize_hand(hand(0.6, 0.4, 0.25))
    np.testing.assert_allclose(near, far, atol=1e-5)
    assert np.abs(near).max() == pytest.approx(1.0)


@pytest.mark.parametrize("frames", [1, 7, SEQ_LEN, 90])
def test_sequences_always_have_the_same_length(frames):
    out = F.sequence_to_vector(np.ones((frames, F.FRAME_DIM)))
    assert out.shape == (SEQ_LEN * F.FRAME_DIM,)
    np.testing.assert_allclose(out, 1.0)


def test_empty_sequence_is_all_zeros():
    out = F.sequence_to_vector([])
    assert out.shape == (SEQ_LEN * F.FRAME_DIM,)
    assert not out.any()


def test_older_models_get_only_the_shape_values():
    frames = np.tile(np.arange(F.FRAME_DIM), (SEQ_LEN, 1))
    out = F.sequence_to_vector(frames, F.SHAPE_DIM).reshape(SEQ_LEN, F.SHAPE_DIM)
    np.testing.assert_allclose(out, frames[:, :F.SHAPE_DIM])


def test_same_hand_detected_twice_is_merged():
    slots = F.hand_slots(results(("Left", 0.9, hand()), ("Right", 0.6, hand())))
    assert slots["Left"] is not None and slots["Right"] is None


def test_two_hands_with_the_same_label_are_split_by_position():
    a, b = hand(0.2), hand(0.7)
    slots = F.hand_slots(results(("Right", 0.9, b), ("Right", 0.8, a)))
    assert slots["Left"] is a and slots["Right"] is b


def test_no_hands():
    assert F.hand_slots(results()) == {"Left": None, "Right": None}
