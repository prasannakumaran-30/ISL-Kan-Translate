"""
live_demo.py - YOU lock the sign, then add it.

While you sign, the prediction may flicker (EAT, WATER, DRINK ...).
The moment it shows the right sign, press L to LOCK it (it freezes on screen),
then press ENTER to add it. Missed it? Press 1, 2 or 3 to lock a recent sign.
Press e to build the sentence with Gemini and translate it.

Keys: L lock/unlock | 1/2/3 lock recent | ENTER add locked | m words/letters
      SPACE finish spelled word | e END | b back | c clear | t language | q quit
"""
import argparse
import html
import json
import os
import time
import webbrowser
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np

from config import (CAMERA_INDEX, CLIP_SECONDS, DEFAULT_LANGUAGE, GROUPS, LANGUAGES,
                    MAX_GLOSSES, NONE_LABEL, OUTPUT_HTML, PREDICT_EVERY, group_paths)
from features import frame_features, make_hands, make_pose, model_frame_dim, open_camera, sequence_to_vector
from gemini_sentence import gloss_text, make_sentence

# ---- display settings (change here) ----
HOLD_SECONDS = 0.6    # a shown sign stays at least this long, so you have time to press ENTER
RECENT_COUNT = 3      # how many recent signs are listed for keys 1/2/3

mp_draw = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands
MODE_NAME = {"words": "WORDS", "spell": "LETTERS/NUMBERS"}


def load_model(group):
    p = group_paths(group)
    if not os.path.exists(p["model"]):
        return None
    model = joblib.load(p["model"])
    model.n_jobs = 1
    with open(p["labels"], encoding="utf-8") as f:
        labels = json.load(f)
    return model, labels


def write_page(glosses, spelling, locked, recent, mode, result, lang, status):
    """Browser page (OpenCV cannot draw Kannada). Reloads every second."""
    e = html.escape
    current = gloss_text(glosses) + (f"  {spelling}_" if spelling else "")
    rec = "  ·  ".join(f"{i + 1} {e(r)}" for i, r in enumerate(recent))
    rows = ""
    if result:
        main = result["translations"].get(lang, "")
        others = "".join(f"<tr><td>{e(LANGUAGES[c])}</td><td>{e(t)}</td></tr>"
                         for c, t in result["translations"].items() if c != lang and t)
        rows = (f'<div class="gl">Signed: {e(gloss_text(result["glosses"]))}</div>'
                f'<div class="en">{e(result["english"])}</div>'
                f'<div class="tr">{e(main)}</div><div class="lang">{e(LANGUAGES[lang])}</div>'
                f'<table>{others}</table>')
        if result["error"] and result["source"] == "fallback":
            rows += f'<div class="err">Gemini error: {e(result["error"])[:300]}</div>'
    page = f"""<!doctype html><html><head><meta charset="utf-8">
<meta http-equiv="refresh" content="1"><title>Sign to Sentence</title>
<style>body{{background:#111;color:#eee;font-family:sans-serif;text-align:center;padding:4vh 4vw}}
.mode{{color:#888;font-size:18px}} .lock{{color:#ff0;font-size:32px;min-height:42px}} .rec{{color:#6f6;font-size:22px;min-height:30px}}
.now{{font-size:30px;color:#8fd;min-height:38px;margin-top:10px}} .st{{color:#888;font-size:18px;margin-bottom:4vh}}
.gl{{color:#999;font-size:20px}} .en{{font-size:44px;margin-top:12px}}
.tr{{font-size:60px;color:#ffd54a;margin-top:24px}} .lang{{color:#888;font-size:18px}}
table{{margin:28px auto;font-size:22px;color:#ccc;border-spacing:18px 6px}} td:first-child{{color:#777;text-align:right}}
.err{{color:#f77;font-size:16px;margin-top:20px}}</style></head><body>
<div class="mode">Mode: {MODE_NAME[mode]}</div>
<div class="lock">{("LOCKED: " + e(locked) + "  (ENTER to add)") if locked else "&nbsp;"}</div><div class="rec">{("Recent: " + rec) if rec else "&nbsp;"}</div>
<div class="now">{e(current) or "&nbsp;"}</div><div class="st">{e(status)}</div>{rows}</body></html>"""
    tmp = OUTPUT_HTML + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(page)
        os.replace(tmp, OUTPUT_HTML)
    except OSError:
        pass


def draw_text(img, text, y, color=(255, 255, 255), scale=0.7):
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX)
    args = parser.parse_args()

    models = {g: load_model(g) for g in GROUPS}
    modes = [g for g in GROUPS if models[g]]
    if not modes:
        print("No trained model. Run: python extract_keypoints.py words  then  python train.py words")
        return
    if not os.environ.get("GEMINI_API_KEY"):
        print("[warn] GEMINI_API_KEY not set - sentences will show plain words only")

    cap = open_camera(args.camera)
    if not cap.isOpened():
        print("Could not open the webcam. Try --camera 1")
        return
    hands = make_hands()
    pose = make_pose() if any(m and model_frame_dim(m[0]) > 84 for m in models.values()) else None
    pool = ThreadPoolExecutor(max_workers=1)      # Gemini runs in the background

    mode = modes[0]
    window = deque()
    glosses, spelling = [], ""                    # confirmed words, letters being spelled
    shown, shown_since = None, 0.0                # sign on screen right now (None = nothing)
    recent = []                                   # last few different signs, newest first
    locked = None                                 # frozen sign, added with ENTER
    result, pending = None, None
    lang_codes = list(LANGUAGES)
    lang = DEFAULT_LANGUAGE
    frame_count = 0
    status = "Sign - when the right sign shows, press L to lock it"

    def page():
        write_page(glosses, spelling, locked, recent, mode, result, lang, status)

    def commit_spelling():
        nonlocal spelling
        if spelling:
            glosses.append("#" + spelling)
            spelling = ""

    def add(sign):
        """Add a sign to the sentence (or to the word being spelled)."""
        nonlocal spelling, status
        if not sign:
            status = "Nothing to add - sign until it shows on screen"
        elif mode == "spell":
            spelling += sign
            status = f"Added {sign}. Next letter, or m to go back to words"
        elif len(glosses) < MAX_GLOSSES:
            glosses.append(sign)
            status = f"Added {sign}. Next sign, or e to finish"

    def reset_view():
        nonlocal shown, locked
        window.clear(); recent.clear(); shown = None; locked = None

    def lock(sign):
        nonlocal locked, status
        if sign:
            locked = sign
            status = f"LOCKED {sign} - press ENTER to add, L to unlock"
        else:
            status = "Nothing to lock - sign until it shows on screen"

    page()
    webbrowser.open(Path(OUTPUT_HTML).resolve().as_uri())

    while True:
        ok, frame = cap.read()
        if not ok:
            print("No webcam frame, stopping.")
            break
        now = time.time()
        frame_count += 1

        # 1) features; keep the last CLIP_SECONDS of this mode
        vec, results, hand_found = frame_features(hands, frame, pose)
        window.append((now, vec, hand_found))
        while now - window[0][0] > CLIP_SECONDS[mode]:
            window.popleft()

        # 2) Gemini finished?
        if pending is not None and pending.done():
            result, pending = pending.result(), None
            status = "Done - sign the next sentence" if result["source"] != "fallback" else "Gemini failed - showing words"
            print(f"\n{gloss_text(result['glosses'])}\n  -> {result['english']}  [{result['source']}]")
            for c, t in result["translations"].items():
                print(f"     {LANGUAGES[c]}: {t}")
            if result["error"] and result["source"] == "fallback":
                print("  error:", result["error"])
            page()

        # 3) predict; update the shown sign (held at least HOLD_SECONDS) and the recent list
        if frame_count % PREDICT_EVERY == 0:
            model, labels = models[mode]
            if any(found for _, _, found in window):
                x = sequence_to_vector([v for _, v, _ in window], model_frame_dim(model)).reshape(1, -1)
                probs = model.predict_proba(x)[0]
                pred = labels[int(np.argmax(probs))]
            else:
                pred = NONE_LABEL
            pred = None if pred == NONE_LABEL else pred
            if pred != shown and (shown is None or now - shown_since >= HOLD_SECONDS):
                shown, shown_since = pred, now
                if shown:
                    if shown in recent:
                        recent.remove(shown)
                    recent.insert(0, shown)
                    del recent[RECENT_COUNT:]
                page()

        # 4) overlay (no confidence numbers)
        if results.multi_hand_landmarks:
            for lms in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, lms, mp_hands.HAND_CONNECTIONS)
        view = cv2.flip(frame, 1)
        h, w = view.shape[:2]
        cv2.rectangle(view, (0, 0), (w, 165), (30, 30, 30), -1)
        draw_text(view, f"[{MODE_NAME[mode]}]  Seeing: {shown or '-'}", 30,
                  (0, 255, 0) if shown else (150, 150, 150), 0.8)
        if locked:
            draw_text(view, f"LOCKED: {locked}   (ENTER add, L unlock)", 64, (0, 255, 255), 0.9)
        else:
            draw_text(view, "LOCKED: -   (press L to lock)", 64, (150, 150, 150), 0.9)
        rec = "   ".join(f"{i + 1}:{r}" for i, r in enumerate(recent))
        draw_text(view, "Recent: " + (rec or "-"), 94, (180, 255, 180), 0.6)
        draw_text(view, "Sentence: " + (gloss_text(glosses) + (f" {spelling}_" if spelling else "") or "-"), 124)
        draw_text(view, status, 154, (0, 255, 255), 0.55)
        if result:
            cv2.rectangle(view, (0, h - 75), (w, h - 28), (0, 90, 0), -1)
            draw_text(view, result["english"], h - 42, (255, 255, 255), 0.8)
        draw_text(view, "L lock | 1/2/3 lock recent | ENTER add | m mode | SPACE end word | e END | b back | c clear | t lang | q quit",
                  h - 8, (200, 200, 200), 0.42)
        cv2.imshow("Sign to Sentence", view)

        # 5) keys
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key in (ord("l"), ord("L")):                # L: lock the shown sign (or unlock)
            if locked:
                locked = None
                status = "Unlocked - sign again"
            else:
                lock(shown)
            page()
        elif key in (ord("1"), ord("2"), ord("3")):      # lock a sign from the recent list
            i = key - ord("1")
            lock(recent[i] if i < len(recent) else None); page()
        elif key == 13:                                   # ENTER: add the locked sign
            if locked:
                add(locked)
                locked = None
            else:
                status = "Nothing locked - press L when the right sign shows"
            page()
        elif key == ord("m"):
            if len(modes) < 2:
                status = "Letters/numbers model not trained yet"
            else:
                commit_spelling()
                mode = modes[(modes.index(mode) + 1) % len(modes)]
                reset_view()
                status = f"{MODE_NAME[mode]} mode"
            page()
        elif key == ord(" ") and mode == "spell":
            commit_spelling(); status = "Word finished"; page()
        elif key == ord("e"):                             # END: build the sentence
            commit_spelling()
            if not glosses:
                status = "Add at least one sign first"
            elif pending is not None:
                status = "Still working on the previous sentence..."
            else:
                pending = pool.submit(make_sentence, list(glosses))
                glosses = []
                recent.clear()
                locked = None
                status = "Building sentence with Gemini..."
            page()
        elif key == ord("b"):
            if spelling:
                spelling = spelling[:-1]
            elif glosses:
                glosses.pop()
            page()
        elif key == ord("c"):
            glosses, spelling, locked = [], "", None
            recent.clear(); status = "Cleared"; page()
        elif key == ord("t"):
            lang = lang_codes[(lang_codes.index(lang) + 1) % len(lang_codes)]
            print("Display language:", LANGUAGES[lang])
            page()

    pool.shutdown(wait=False)
    cap.release()
    hands.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
