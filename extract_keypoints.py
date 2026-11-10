"""
extract_keypoints.py - Turn recorded clips into feature vectors for one group.
Usage: python extract_keypoints.py words   (or: spell)
"""
import glob
import os
import sys
from collections import Counter

import cv2
import numpy as np

from config import DATA_DIR, GROUPS, NONE_LABEL, group_paths
from features import frame_features, make_hands, sequence_to_vector


def process_clip(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    hands = make_hands()
    vectors, hand_frames = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        vec, _, found = frame_features(hands, frame)
        vectors.append(vec)
        hand_frames += int(found)
    cap.release()
    hands.close()
    return vectors, hand_frames


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in GROUPS:
        print(f"Usage: python extract_keypoints.py <{'|'.join(GROUPS)}>")
        return
    group = sys.argv[1]
    paths = group_paths(group)

    X, y = [], []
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
            vectors, hand_frames = out
            if not vectors:
                print(f"[skip] no frames in {path}")
                continue
            if hand_frames == 0 and label != NONE_LABEL:
                print(f"[skip] no hands detected in {path}")
                continue
            X.append(sequence_to_vector(vectors))
            y.append(label)
        print(f"{label:>9}: {len(files)} clips")

    if not X:
        print("No usable clips. Record with record_clips.py first.")
        return
    X, y = np.stack(X), np.array(y)
    np.save(paths["x"], X)
    np.save(paths["y"], y)
    print(f"\nSaved {paths['x']} {X.shape}")
    print(dict(sorted(Counter(y).items())))


if __name__ == "__main__":
    main()
