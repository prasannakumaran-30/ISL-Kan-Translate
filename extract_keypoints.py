"""
extract_keypoints.py - Turn recorded clips into feature vectors for one group.

Usage: python extract_keypoints.py words   (or: spell)
data/<group>/<label>/*.mp4 -> per-frame features -> resample to SEQ_LEN -> X_<group>.npy, y_<group>.npy
"""
import glob
import os
import sys
from collections import Counter

import cv2
import numpy as np

from config import DATA_DIR, GROUPS, NONE_LABEL, group_paths
from record_clips import signer_of
from features import SHAPE_DIM, USE_BODY, frame_features, make_hands, make_pose, sequence_to_vector


def process_clip(path):
    """Return (per-frame vectors, frames with a hand, hand frames where the body was found),
    or None if the clip can't open."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    hands, pose = make_hands(), make_pose()  # fresh detectors per clip
    vectors, hand_frames, body_frames = [], 0, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        vec, _, found = frame_features(hands, frame, pose)
        vectors.append(vec)
        hand_frames += int(found)
        body_frames += int(found and len(vec) > SHAPE_DIM and vec[SHAPE_DIM:].any())
    cap.release()
    hands.close()
    if pose is not None:
        pose.close()
    return vectors, hand_frames, body_frames


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in GROUPS:
        print(f"Usage: python extract_keypoints.py <{'|'.join(GROUPS)}>")
        return
    group = sys.argv[1]
    paths = group_paths(group)

    X, y, who = [], [], []
    total_hand, total_body = 0, 0
    for label in GROUPS[group]:
        files = sorted(glob.glob(os.path.join(DATA_DIR, group, label, "*.mp4")))
        if not files:
            print(f"[warn] no clips for '{label}'")
            continue
        for path in files:
            out = process_clip(path)
            if out is None:
                print(f"[skip] cannot open {path}")
                continue
            vectors, hand_frames, body_frames = out
            total_hand += hand_frames
            total_body += body_frames
            if not vectors:
                print(f"[skip] no frames in {path}")
                continue
            # A real sign must show hands; a "none" clip may have zero hands
            if hand_frames == 0 and label != NONE_LABEL:
                print(f"[skip] no hands detected in {path}")
                continue
            X.append(sequence_to_vector(vectors))
            y.append(label)
            who.append(signer_of(path))
        print(f"{label:>9}: {len(files)} clips")

    if not X:
        print("No usable clips. Record with record_clips.py first.")
        return
    X, y = np.stack(X), np.array(y)
    np.save(paths["x"], X)
    np.save(paths["y"], y)
    np.save(paths["signers"], np.array(who))
    print(f"\nSaved {paths['x']} {X.shape}")
    print(dict(sorted(Counter(y).items())))
    print("Clips per signer:", dict(sorted(Counter(who).items())))
    if USE_BODY:
        share = total_body / total_hand if total_hand else 0.0
        print(f"Hand position relative to the body found in {share:.0%} of frames with hands.")
        if share < 0.6:
            print("[warn] The nose and shoulders were often out of view. Record with your head and both\n"
                  "       shoulders visible, or the hand-position features will mostly be zero.")


if __name__ == "__main__":
    main()
