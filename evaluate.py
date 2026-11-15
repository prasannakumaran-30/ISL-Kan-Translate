"""
evaluate.py - Measure how well each model works and save the numbers for the
results dashboard (http://127.0.0.1:5000/results).

Usage:
    python evaluate.py            # every group that has extracted data
    python evaluate.py words      # just one group

Reads X_<group>.npy / y_<group>.npy (made by extract_keypoints.py). It never
changes model_<group>.pkl - train.py still makes the model the demo uses.
Writes results/results_<group>.json.

What it measures
  1. Hold-out test: the same 80/20 split as train.py (random_state=42), so the
     accuracy matches what train.py printed.
  2. 5-fold cross-validation: every clip is tested once, showing how stable the
     score is across different splits.
  3. Per-class precision / recall / F1 and the confusion matrix.
  4. What the model looks at: feature importance per hand joint and per frame.
  5. Confidence threshold: how many predictions would pass CONF_THRESHOLD and
     how accurate those are. The live app does not threshold; it shows the
     top guess and the signer confirms it. This shows why.
  6. Speed: time to classify one sign on this computer.
"""
import json
import os
import platform
import sys
import time
from datetime import datetime

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, train_test_split

from config import BASE_DIR, CONF_THRESHOLD, GROUPS, SEQ_LEN, group_paths
from features import MIRROR_AUGMENT, augment, mirror_clips

RESULTS_DIR = os.path.join(BASE_DIR, "results")
N_TREES = 200            # same as train.py
JOINTS = 21
SHAPE_DIM = 84           # left hand 21 x (x, y), then right hand 21 x (x, y); then 4 hand-position values (if used)
JOINT_NAMES = [
    "Wrist", "Thumb base", "Thumb lower", "Thumb upper", "Thumb tip",
    "Index knuckle", "Index lower", "Index upper", "Index tip",
    "Middle knuckle", "Middle lower", "Middle upper", "Middle tip",
    "Ring knuckle", "Ring lower", "Ring upper", "Ring tip",
    "Little knuckle", "Little lower", "Little upper", "Little tip",
]


def new_model():
    return RandomForestClassifier(n_estimators=N_TREES, random_state=42, n_jobs=-1)


def evaluate(group):
    paths = group_paths(group)
    if not os.path.exists(paths["x"]):
        print(f"[skip] {group}: {paths['x']} not found. Run: python extract_keypoints.py {group}")
        return None
    X, y = np.load(paths["x"]), np.load(paths["y"]).astype(str)
    who = (np.load(paths["signers"]).astype(str) if os.path.exists(paths.get("signers", ""))
           else np.array(["signer1"] * len(y)))
    if len(who) != len(y):                             # features re-extracted without signer names
        who = np.array(["signer1"] * len(y))
    classes, counts = np.unique(y, return_counts=True)
    if counts.min() < 2:
        print(f"[skip] {group}: every sign needs at least 2 clips")
        return None
    order = [c for c in GROUPS[group] if c in classes]          # vocabulary order, "none" last
    frame_dim = X.shape[1] // SEQ_LEN
    has_place = frame_dim > SHAPE_DIM
    print(f"\n=== {group}: {len(X)} clips, {len(order)} signs ===")

    # 1) hold-out test, identical to train.py
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    model = new_model()
    t0 = time.perf_counter()
    model.fit(*augment(X_tr, y_tr))                    # same training as train.py
    train_seconds = time.perf_counter() - t0
    proba = model.predict_proba(X_te)
    pred = model.classes_[proba.argmax(1)]
    conf = proba.max(1)
    acc = accuracy_score(y_te, pred)
    macro_f1 = f1_score(y_te, pred, average="macro", zero_division=0)
    print(f"hold-out accuracy {acc:.3f}   macro F1 {macro_f1:.3f}")

    p, r, f, s = precision_recall_fscore_support(y_te, pred, labels=order, zero_division=0)
    per_class = [{"label": c, "precision": round(float(p[i]), 4), "recall": round(float(r[i]), 4),
                  "f1": round(float(f[i]), 4), "test_clips": int(s[i]),
                  "total_clips": int(counts[list(classes).index(c)])} for i, c in enumerate(order)]
    cm = confusion_matrix(y_te, pred, labels=order)
    mistakes = [{"true": order[i], "predicted": order[j], "count": int(cm[i, j])}
                for i in range(len(order)) for j in range(len(order)) if i != j and cm[i, j] > 0]
    mistakes.sort(key=lambda m: -m["count"])

    # 2) 5-fold cross-validation
    #    plus 2c) left-handed signers: each test fold is also mirrored, and a model trained
    #    WITHOUT mirrored copies is compared with one trained WITH them
    k = int(min(5, counts.min()))
    folds, acc_mirror = [], {"right_plain": [], "left_plain": [], "right_aug": [], "left_aug": []}
    for tr, te in StratifiedKFold(n_splits=k, shuffle=True, random_state=42).split(X, y):
        Xm = mirror_clips(X[te])
        plain = new_model().fit(X[tr], y[tr])
        aug = new_model().fit(np.concatenate([X[tr], mirror_clips(X[tr])]), np.concatenate([y[tr], y[tr]]))
        acc_mirror["right_plain"].append(accuracy_score(y[te], plain.predict(X[te])))
        acc_mirror["left_plain"].append(accuracy_score(y[te], plain.predict(Xm)))
        acc_mirror["right_aug"].append(accuracy_score(y[te], aug.predict(X[te])))
        acc_mirror["left_aug"].append(accuracy_score(y[te], aug.predict(Xm)))
        used = acc_mirror["right_aug"] if MIRROR_AUGMENT else acc_mirror["right_plain"]
        folds.append(round(float(used[-1]), 4))
    print(f"{k}-fold CV {np.mean(folds):.3f} +/- {np.std(folds):.3f}")
    mirror = {"augment_used": MIRROR_AUGMENT, **{key: round(float(np.mean(v)), 4) for key, v in acc_mirror.items()}}

    # 2d) new signers: train on everyone except one person, test on that person
    names, per = sorted(set(who)), {}
    signers = {"counts": {n: int((who == n).sum()) for n in names}, "unseen": None, "unseen_mean": None}
    if len(names) >= 2:
        for n in names:
            test = who == n
            m = new_model().fit(*augment(X[~test], y[~test]))
            per[n] = round(float(accuracy_score(y[test], m.predict(X[test]))), 4)
        signers["unseen"] = per
        signers["unseen_mean"] = round(float(np.mean(list(per.values()))), 4)
        print("new signer (never seen in training): " + ", ".join(f"{n} {a:.3f}" for n, a in per.items()))
    print(f"other hand (mirrored) signing: {mirror['left_plain']:.3f} without mirrored training data, "
          f"{mirror['left_aug']:.3f} with it  (same hand: {mirror['right_plain']:.3f} -> {mirror['right_aug']:.3f})")

    # 2b) what the hand-position features add: same CV with hand shape only
    ablation = None
    if has_place:
        shape_cols = np.concatenate([np.arange(f * frame_dim, f * frame_dim + SHAPE_DIM) for f in range(SEQ_LEN)])
        Xs = X[:, shape_cols]
        shape_folds = []
        for tr, te in StratifiedKFold(n_splits=k, shuffle=True, random_state=42).split(Xs, y):
            m = new_model().fit(*augment(Xs[tr], y[tr]))
            shape_folds.append(float(accuracy_score(y[te], m.predict(Xs[te]))))
        ablation = {"shape_only_cv": round(float(np.mean(shape_folds)), 4),
                    "shape_and_place_cv": round(float(np.mean(folds)), 4)}
        print(f"hand shape only {np.mean(shape_folds):.3f}  ->  with hand position {np.mean(folds):.3f}")

    # 4) feature importance: (frames, hand, joint, xy)
    full = model.feature_importances_.reshape(SEQ_LEN, frame_dim)
    imp = full[:, :SHAPE_DIM].reshape(SEQ_LEN, 2, JOINTS, 2)
    per_joint = imp.sum(axis=(0, 3))                  # (hand, joint)
    per_frame = full.sum(axis=1)                      # (frame,)
    per_hand = per_joint.sum(axis=1)
    place_share = float(full[:, SHAPE_DIM:].sum()) if has_place else 0.0

    # 5) confidence threshold (what automatic acceptance would do)
    passed = conf >= CONF_THRESHOLD
    thr_curve = []
    for t in np.round(np.arange(0.3, 0.96, 0.05), 2):
        mask = conf >= t
        thr_curve.append({"threshold": float(t), "accepted": round(float(mask.mean()), 4),
                          "accuracy": round(float((pred[mask] == y_te[mask]).mean()), 4) if mask.any() else None})

    # 6) speed: one sign at a time, like the live demo
    one = X_te[:1]
    model.n_jobs = 1                                   # the live app predicts on one core
    model.predict_proba(one)                           # warm-up
    reps = 50
    t0 = time.perf_counter()
    for _ in range(reps):
        model.predict_proba(one)
    ms = (time.perf_counter() - t0) / reps * 1000

    out = {
        "group": group,
        "created": datetime.now().isoformat(timespec="seconds"),
        "computer": f"{platform.system()} {platform.release()}",
        "dataset": {"clips": int(len(X)), "signs": len(order),
                    "missing": [c for c in GROUPS[group] if c not in classes],
                    "train_clips": int(len(X_tr)), "test_clips": int(len(X_te)),
                    "frames_per_clip": SEQ_LEN, "features": int(X.shape[1]),
                    "values_per_frame": int(frame_dim), "hand_position": bool(has_place)},
        "model": {"type": "Random Forest", "trees": N_TREES, "train_seconds": round(train_seconds, 2),
                  "ms_per_prediction": round(ms, 2)},
        "holdout": {"accuracy": round(float(acc), 4), "macro_f1": round(float(macro_f1), 4)},
        "cv": {"folds": folds, "mean": round(float(np.mean(folds)), 4), "std": round(float(np.std(folds)), 4)},
        "ablation": ablation,
        "mirror": mirror,
        "signers": signers,
        "per_class": per_class,
        "labels": order,
        "confusion": cm.tolist(),
        "mistakes": mistakes[:8],
        "threshold": {"value": CONF_THRESHOLD, "accepted": round(float(passed.mean()), 4),
                      "accuracy_when_accepted": round(float((pred[passed] == y_te[passed]).mean()), 4) if passed.any() else None,
                      "curve": thr_curve},
        "importance": {"joint_names": JOINT_NAMES,
                       "left": [round(float(v), 5) for v in per_joint[0]],
                       "right": [round(float(v), 5) for v in per_joint[1]],
                       "hands": {"left": round(float(per_hand[0]), 4), "right": round(float(per_hand[1]), 4)},
                       "position": round(place_share, 4),
                       "frames": [round(float(v), 5) for v in per_frame]},
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"results_{group}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(f"saved {path}")
    return out


def main():
    groups = sys.argv[1:] or list(GROUPS)
    bad = [g for g in groups if g not in GROUPS]
    if bad:
        print(f"Usage: python evaluate.py [{'|'.join(GROUPS)}]")
        return
    done = [g for g in groups if evaluate(g)]
    if done:
        print("\nOpen http://127.0.0.1:5000/results (start the app with: python app.py)")


if __name__ == "__main__":
    main()
