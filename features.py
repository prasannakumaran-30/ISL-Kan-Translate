"""
features.py - Feature code shared by recording, extraction and the live app,
so training data and live data are always computed the same way.

Per frame (88 values):
  0-83   hand SHAPE : left hand 21 x (x, y) + right hand 21 x (x, y), measured from the
                      wrist and scaled to hand size (where the hand is does not matter)
  84-87  hand PLACE : centre of the left / right palm relative to the nose, measured in
                      shoulder widths (x, y). This tells DRINK at the mouth from a sign at
                      the chest, and does not depend on how far the signer sits or how
                      tall they are.
Per clip : frames resampled to SEQ_LEN, flattened -> SEQ_LEN * 88 values.

Models trained before hand PLACE existed expect 84 values per frame; the app detects
this from the model and drops the extra columns, so old models keep working.
"""
import os

import cv2
import mediapipe as mp
import numpy as np

from config import SEQ_LEN

HAND_DIM = 21 * 2               # 42 values per hand
SHAPE_DIM = HAND_DIM * 2        # 84 values: both hands' shape
PLACE_DIM = 4                   # 4 values: both palms relative to the body
FRAME_DIM = SHAPE_DIM + PLACE_DIM

USE_BODY = True                 # False -> hand shape only (the original 84-value features)
MIRROR_AUGMENT = True           # also train on mirrored copies of every clip (signers who use the other hand)

mp_hands = mp.solutions.hands
mp_pose = mp.solutions.pose
NOSE, L_SHOULDER, R_SHOULDER = 0, 11, 12
PALM = (0, 5, 17)               # wrist, index knuckle, little-finger knuckle


def open_camera(index):
    """Open a webcam. DirectShow opens much faster on Windows."""
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    return cv2.VideoCapture(index, backend)


def make_hands():
    """
    MediaPipe Hands in video mode. It is asked for up to 4 hands although a signer has 2:
    MediaPipe sometimes tracks the same hand twice, and with a limit of 2 that "ghost"
    copy uses up the second place, so the real other hand is not found for a while.
    hand_slots() removes the ghost copies and keeps at most one left and one right hand.
    """
    return mp_hands.Hands(static_image_mode=False, max_num_hands=4,
                          min_detection_confidence=0.5, min_tracking_confidence=0.5)


def make_pose():
    """MediaPipe Pose (lightest model) for the nose and shoulders, or None if body features are off."""
    if not USE_BODY:
        return None
    return mp_pose.Pose(static_image_mode=False, model_complexity=0, smooth_landmarks=True,
                        min_detection_confidence=0.5, min_tracking_confidence=0.5)


def _normalize_hand(hand_landmarks):
    """21 landmarks -> 42 numbers that ignore hand position and size."""
    pts = np.array([[lm.x, lm.y] for lm in hand_landmarks.landmark], dtype=np.float32)
    pts -= pts[0]                    # wrist becomes (0, 0)
    biggest = np.abs(pts).max()
    if biggest > 0:
        pts /= biggest               # scale into [-1, 1]
    return pts.flatten()


def body_frame(pose_landmarks, aspect):
    """
    Nose position and shoulder width from MediaPipe Pose, in units where x and y are
    comparable (x is multiplied by width/height). Returns (nose_xy, shoulder_width) or None.
    """
    if pose_landmarks is None:
        return None
    lm = pose_landmarks.landmark
    if min(lm[NOSE].visibility, lm[L_SHOULDER].visibility, lm[R_SHOULDER].visibility) < 0.3:
        return None
    nose = np.array([lm[NOSE].x * aspect, lm[NOSE].y], dtype=np.float32)
    ls = np.array([lm[L_SHOULDER].x * aspect, lm[L_SHOULDER].y], dtype=np.float32)
    rs = np.array([lm[R_SHOULDER].x * aspect, lm[R_SHOULDER].y], dtype=np.float32)
    width = float(np.linalg.norm(ls - rs))
    if width < 1e-3:
        return None
    return nose, width


def palm_place(hand_landmarks, body, aspect):
    """Palm centre relative to the nose, in shoulder widths -> 2 numbers."""
    pts = hand_landmarks.landmark
    centre = np.array([np.mean([pts[i].x for i in PALM]) * aspect,
                       np.mean([pts[i].y for i in PALM])], dtype=np.float32)
    nose, width = body
    return (centre - nose) / width


def _same_hand(a, b):
    """
    True if two detections are the same hand found twice: their 21 points lie almost on
    top of each other. Two real hands, even touching or overlapping, have their wrists
    and fingers in different places, so they are never merged.
    """
    pa = np.array([[p.x, p.y] for p in a.landmark]); pb = np.array([[p.x, p.y] for p in b.landmark])
    size = max(np.linalg.norm(pa[0] - pa[9]), np.linalg.norm(pb[0] - pb[9]), 1e-6)   # wrist to middle knuckle
    return float(np.mean(np.linalg.norm(pa - pb, axis=1))) / size < DUPLICATE_DISTANCE


DUPLICATE_DISTANCE = 0.25       # mean point distance, in hand sizes, below which two detections are one hand


def hand_slots(results):
    """
    MediaPipe hand results -> {"Left": landmarks or None, "Right": landmarks or None}.
    1. Ghost copies (the same hand detected twice, points on top of each other) are
       merged: the more confident one is kept.
    2. At most one hand per side. If MediaPipe gives both hands the same label, the hand
       further to the left in the image gets "Left" (MediaPipe's label for that hand on
       an un-mirrored webcam image), the other "Right".
    """
    slots = {"Left": None, "Right": None}
    if not results.multi_hand_landmarks:
        return slots
    found = sorted(((getattr(h.classification[0], "score", 1.0), h.classification[0].label, lms)
                    for lms, h in zip(results.multi_hand_landmarks, results.multi_handedness)),
                   key=lambda t: -t[0])
    kept = []
    for score, label, lms in found:
        if not any(_same_hand(lms, k[2]) for k in kept):
            kept.append((score, label, lms))
    kept = kept[:2]
    if len(kept) == 2 and kept[0][1] == kept[1][1]:
        a, b = sorted(kept, key=lambda t: t[2].landmark[0].x)
        slots["Left"], slots["Right"] = a[2], b[2]
    else:
        for _, label, lms in kept:
            slots[label] = lms
    return slots


def frame_features(hands, frame_bgr, pose=None):
    """
    One BGR frame -> (feature vector, MediaPipe hand results, hand_found).
    84 values without a pose detector, 88 with one (see top of file).
    Order is always left hand then right hand; anything missing is zeros.
    """
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)
    slots = hand_slots(results)

    zeros = np.zeros(HAND_DIM, dtype=np.float32)
    shape = [(_normalize_hand(slots[s]) if slots[s] is not None else zeros) for s in ("Left", "Right")]
    found = bool(results.multi_hand_landmarks)
    if pose is None:
        return np.concatenate(shape), results, found

    place = np.zeros(PLACE_DIM, dtype=np.float32)
    if found:
        h, w = frame_bgr.shape[:2]
        aspect = w / h
        body = body_frame(pose.process(rgb).pose_landmarks, aspect)
        if body is not None:
            for k, s in enumerate(("Left", "Right")):
                if slots[s] is not None:
                    place[2 * k:2 * k + 2] = palm_place(slots[s], body, aspect)
    return np.concatenate(shape + [place]), results, found


def sequence_to_vector(frame_vectors, frame_dim=None):
    """
    Any number of per-frame vectors -> exactly SEQ_LEN frames (linear interpolation
    over frame index) -> one flat vector of SEQ_LEN * frame_dim.
    Used for training clips AND the live buffer. If frame_dim is smaller than the
    vectors (an older 84-value model), the extra columns are dropped.
    """
    arr = np.asarray(frame_vectors, dtype=np.float32)
    if frame_dim is None:
        frame_dim = arr.shape[1] if arr.ndim == 2 and len(arr) else FRAME_DIM
    if len(arr) == 0:
        return np.zeros(SEQ_LEN * frame_dim, dtype=np.float32)
    if arr.shape[1] < frame_dim:                      # pad if a model wants columns we lack
        arr = np.pad(arr, ((0, 0), (0, frame_dim - arr.shape[1])))
    arr = arr[:, :frame_dim]
    if len(arr) == 1:
        arr = np.repeat(arr, 2, axis=0)              # interpolation needs 2+ points

    old_t = np.linspace(0.0, 1.0, len(arr))
    new_t = np.linspace(0.0, 1.0, SEQ_LEN)
    out = np.empty((SEQ_LEN, frame_dim), dtype=np.float32)
    for j in range(frame_dim):
        out[:, j] = np.interp(new_t, old_t, arr[:, j])
    return out.flatten()


def model_frame_dim(model):
    """How many values per frame a trained model expects (84 = old shape-only, 88 = with body)."""
    n = getattr(model, "n_features_in_", SEQ_LEN * FRAME_DIM)
    return n // SEQ_LEN


def mirror_clips(X):
    """
    Mirror clips left-right, as if the sign were made with the other dominant hand:
    the two hand slots swap places and every x value changes sign (y is unchanged).
    Works on a batch of flat clip vectors with 84 or 88 values per frame.
    """
    X = np.asarray(X, dtype=np.float32)
    frame_dim = X.shape[1] // SEQ_LEN
    F = X.reshape(len(X), SEQ_LEN, frame_dim).copy()
    shape = F[:, :, :SHAPE_DIM].reshape(len(X), SEQ_LEN, 2, 21, 2)[:, :, ::-1].copy()
    shape[..., 0] *= -1
    F[:, :, :SHAPE_DIM] = shape.reshape(len(X), SEQ_LEN, SHAPE_DIM)
    if frame_dim > SHAPE_DIM:
        place = F[:, :, SHAPE_DIM:SHAPE_DIM + PLACE_DIM].reshape(len(X), SEQ_LEN, 2, 2)[:, :, ::-1].copy()
        place[..., 0] *= -1
        F[:, :, SHAPE_DIM:SHAPE_DIM + PLACE_DIM] = place.reshape(len(X), SEQ_LEN, PLACE_DIM)
    return F.reshape(len(X), -1)


def augment(X, y):
    """Training data plus its mirrored copies (if MIRROR_AUGMENT), same labels."""
    if not MIRROR_AUGMENT:
        return X, y
    return np.concatenate([X, mirror_clips(X)]), np.concatenate([y, y])
