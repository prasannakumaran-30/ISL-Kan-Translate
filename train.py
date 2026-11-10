"""
train.py - Train the RandomForest for one group.

Usage: python train.py words   (or: spell)
1) Stratified 80/20 split -> accuracy + classification report (honest score)
2) Refit on ALL clips -> save model_<group>.pkl and labels_<group>.json
"""
import json
import os
import sys

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from config import GROUPS, group_paths
from features import MIRROR_AUGMENT, augment


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in GROUPS:
        print(f"Usage: python train.py <{'|'.join(GROUPS)}>")
        return
    group = sys.argv[1]
    paths = group_paths(group)
    if not os.path.exists(paths["x"]):
        print(f"{paths['x']} not found. Run: python extract_keypoints.py {group}")
        return

    X, y = np.load(paths["x"]), np.load(paths["y"])
    classes, counts = np.unique(y, return_counts=True)
    print(f"{group}: {len(X)} samples, {len(classes)} classes")
    missing = set(GROUPS[group]) - set(classes)
    if missing:
        print(f"[warn] no data for {sorted(missing)} - these can never be predicted")
    if counts.min() < 2:
        print("Each class needs at least 2 clips for a stratified split.")
        return

    # 1) Evaluate on clips the model has never seen
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    if MIRROR_AUGMENT:
        print("Training on every clip plus its mirror image, so signing with the other hand is recognised too.")
    model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(*augment(X_tr, y_tr))
    pred = model.predict(X_te)
    print(f"\nTest accuracy: {accuracy_score(y_te, pred):.3f}\n")
    print(classification_report(y_te, pred, zero_division=0))

    # 2) Final model for the demo uses all clips
    model.fit(*augment(X, y))
    joblib.dump(model, paths["model"])
    with open(paths["labels"], "w", encoding="utf-8") as f:
        json.dump([str(c) for c in model.classes_], f)   # column order of predict_proba
    print(f"Saved {paths['model']} and {paths['labels']}")
    print(f"For charts and the confusion matrix, run: python evaluate.py {group}")


if __name__ == "__main__":
    main()
