"""
features.py - Feature code shared by recording, extraction and the live demo.
Per frame : 84 values = left hand 21 x (x, y) + right hand 21 x (x, y)
Per clip  : frames resampled to SEQ_LEN, flattened -> SEQ_LEN * 84 values
"""
import os

import cv2
import mediapipe as mp
import numpy as np

from config import SEQ_LEN

HAND_DIM = 21 * 2
FRAME_DIM = HAND_DIM * 2

mp_hands = mp.solutions.hands


def open_camera(index):
    """Open a webcam. DirectShow opens much faster on Windows."""
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    return cv2.VideoCapture(index, backend)


def make_hands():
    """MediaPipe Hands in video mode, up to 2 hands (ISL letters are mostly two-handed)."""
    return mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                          min_detection_confidence=0.5, min_tracking_confidence=0.5)


def _normalize_hand(hand_landmarks):
    """21 landmarks -> 42 numbers that ignore hand position and size."""
    pts = np.array([[lm.x, lm.y] for lm in hand_landmarks.landmark], dtype=np.float32)
    pts -= pts[0]
    biggest = np.abs(pts).max()
    if biggest > 0:
        pts /= biggest
    return pts.flatten()


def frame_features(hands, frame_bgr):
    """One BGR frame -> (84-value vector, MediaPipe results, hand_found)."""
    results = hands.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    slots = {"Left": None, "Right": None}
    if results.multi_hand_landmarks:
        for lms, handed in zip(results.multi_hand_landmarks, results.multi_handedness):
            label = handed.classification[0].label
            vec = _normalize_hand(lms)
            if slots[label] is None:
                slots[label] = vec
            else:
                other = "Right" if label == "Left" else "Left"
                if slots[other] is None:
                    slots[other] = vec
    zeros = np.zeros(HAND_DIM, dtype=np.float32)
    left = slots["Left"] if slots["Left"] is not None else zeros
    right = slots["Right"] if slots["Right"] is not None else zeros
    return np.concatenate([left, right]), results, bool(results.multi_hand_landmarks)


def sequence_to_vector(frame_vectors):
    """Any number of frame vectors -> exactly SEQ_LEN frames -> one flat vector."""
    arr = np.asarray(frame_vectors, dtype=np.float32)
    if len(arr) == 0:
        return np.zeros(SEQ_LEN * FRAME_DIM, dtype=np.float32)
    if len(arr) == 1:
        arr = np.repeat(arr, 2, axis=0)
    old_t = np.linspace(0.0, 1.0, len(arr))
    new_t = np.linspace(0.0, 1.0, SEQ_LEN)
    out = np.empty((SEQ_LEN, FRAME_DIM), dtype=np.float32)
    for j in range(FRAME_DIM):
        out[:, j] = np.interp(new_t, old_t, arr[:, j])
    return out.flatten()
