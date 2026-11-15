"""
record_clips.py - Record training clips from the webcam.

Usage:
  python record_clips.py <group> <label|all|missing> [num_clips] [seconds]
Examples:
  python record_clips.py words all        every word + none, one after another
  python record_clips.py words missing    only words that have no clips yet
  python record_clips.py spell all        A-Z, 0-9 + none
  python record_clips.py words WATER 5    5 more clips of WATER
  python record_clips.py spell all --signer ketan    a second person records everything
Saves data/<group>/<label>/clip_NN.mp4 (or clip_<signer>_NN.mp4 with --signer).
Re-running ADDS clips (never overwrites).
SPACE starts each label, s skips a label, q quits.
"""
import argparse
import glob
import os
import re
import time

import cv2

from config import (CAMERA_INDEX, CLIP_SECONDS, CLIPS_PER_CLASS, COUNTDOWN_SECONDS,
                    DATA_DIR, GROUPS, NONE_LABEL)
from features import open_camera

WINDOW = "Recorder"


def show(frame, lines, color=(255, 255, 255)):
    """Mirrored preview with text; returns the key pressed."""
    view = cv2.flip(frame, 1)
    for i, text in enumerate(lines):
        y = 35 + i * 35
        cv2.putText(view, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(view, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    cv2.imshow(WINDOW, view)
    return cv2.waitKey(1) & 0xFF


def clip_files(folder, signer=None):
    """All clips in a folder, or only one signer's clips."""
    files = glob.glob(os.path.join(folder, "clip_*.mp4"))
    if signer is None:
        return files
    return [f for f in files if signer_of(f) == signer]


def signer_of(path):
    """clip_ketan_03.mp4 -> "ketan"; clip_03.mp4 (no name) -> "signer1"."""
    m = re.search(r"clip_(?:([A-Za-z][A-Za-z0-9]*)_)?\d+\.mp4$", os.path.basename(path))
    return (m.group(1) or "signer1").lower() if m else "signer1"


def clip_name(signer, index):
    return f"clip_{index:02d}.mp4" if signer is None else f"clip_{signer}_{index:02d}.mp4"


def next_index(folder, signer=None):
    """Next free clip number for this signer, so new clips never overwrite old ones."""
    pattern = r"clip_(\d+)\.mp4$" if signer is None else rf"clip_{re.escape(signer)}_(\d+)\.mp4$"
    nums = [int(m.group(1)) for f in glob.glob(os.path.join(folder, "clip_*.mp4"))
            if (m := re.search(pattern, os.path.basename(f)))]
    return max(nums) + 1 if nums else 0


def record_label(cap, group, label, num, seconds, size, fps, signer=None):
    """Record `num` clips of one label. Returns 'ok', 'skip' or 'quit'."""
    folder = os.path.join(DATA_DIR, group, label)
    os.makedirs(folder, exist_ok=True)
    start = next_index(folder, signer)
    hint = "idle: hands visible but NOT signing" if label == NONE_LABEL else f"sign: {label}"

    # Wait for SPACE so the signer knows what is next
    while True:
        ok, frame = cap.read()
        if not ok:
            return "quit"
        mine = f"{signer} has {len(clip_files(folder, signer))}" if signer else f"have {len(clip_files(folder))}"
        key = show(frame, [f"Next: {hint}", f"{num} clips x {seconds}s  ({mine})",
                           "SPACE = start   s = skip   q = quit"], (0, 255, 255))
        if key == ord(" "):
            break
        if key == ord("s"):
            return "skip"
        if key == ord("q"):
            return "quit"

    for n in range(num):
        # countdown with live preview
        t0 = time.time()
        while time.time() - t0 < COUNTDOWN_SECONDS:
            ok, frame = cap.read()
            if not ok:
                return "quit"
            left = COUNTDOWN_SECONDS - int(time.time() - t0)
            if show(frame, [hint, f"clip {n + 1}/{num}  ready... {left}"], (0, 255, 255)) == ord("q"):
                return "quit"

        # record raw (un-mirrored) frames for exactly `seconds`
        path = os.path.join(folder, clip_name(signer, start + n))
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        t0, frames, quit_now = time.time(), 0, False
        while time.time() - t0 < seconds:
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(frame)
            frames += 1
            left = seconds - (time.time() - t0)
            if show(frame, [f"REC  {hint}", f"clip {n + 1}/{num}  {left:.1f}s"],
                    (0, 0, 255)) == ord("q"):
                quit_now = True
                break
        writer.release()
        print(f"  saved {path} ({frames} frames)")
        if quit_now:
            return "quit"
    return "ok"


def main():
    parser = argparse.ArgumentParser(description="Record sign clips")
    parser.add_argument("group", choices=list(GROUPS))
    parser.add_argument("label", help="a label from the group, 'all', or 'missing'")
    parser.add_argument("num_clips", type=int, nargs="?", default=None)
    parser.add_argument("seconds", type=float, nargs="?", default=None)
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX)
    parser.add_argument("--signer", default=None,
                        help="name of the person recording, e.g. ketan (letters/digits only). "
                             "Leave out for the original signer.")
    args = parser.parse_args()

    group = args.group
    signer = args.signer.lower() if args.signer else None
    if signer and not re.fullmatch(r"[a-z][a-z0-9]*", signer):
        print("--signer must be one word of letters/digits starting with a letter, e.g. ketan")
        return
    if signer == "signer1":
        signer = None
    num = args.num_clips or CLIPS_PER_CLASS[group]
    seconds = args.seconds or CLIP_SECONDS[group]

    # "hello" -> "HELLO"; "none", "all", "missing" stay lowercase
    label = args.label if args.label in ("all", "missing", NONE_LABEL) else args.label.upper()
    if label == "all":
        labels = GROUPS[group]
    elif label == "missing":
        labels = [lb for lb in GROUPS[group] if not clip_files(os.path.join(DATA_DIR, group, lb), signer)]
        print("Missing:", ", ".join(labels) or "nothing - all labels have clips")
    else:
        labels = [label]
    for lb in labels:
        if lb not in GROUPS[group]:
            print(f"'{lb}' is not in group '{group}': {', '.join(GROUPS[group])}")
            return
    if not labels:
        return

    cap = open_camera(args.camera)
    ok, frame = cap.read()
    if not ok:
        print("Could not read from the webcam. Try --camera 1")
        return
    h, w = frame.shape[:2]
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 1 or fps > 120:
        fps = 30.0             # many webcams report 0; extraction resamples anyway

    for lb in labels:
        print(f"\n== {group}/{lb} ==")
        if record_label(cap, group, lb, num, seconds, (w, h), fps, signer) == "quit":
            print("Stopped.")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
