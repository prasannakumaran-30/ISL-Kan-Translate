
"""
live_demo.py - Sign words/letters one at a time, confirm each with ENTER,
press e to build the sentence with Gemini and translate it.

  sign -> "READY: GO" -> ENTER adds it -> ... -> e = END -> sentence + translations

Keys: ENTER add | m words/letters | SPACE finish spelled word | e END (make sentence)
      b back | c clear | l language | q quit
"""
import argparse
import html
import json
import os
import webbrowser
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import cv2
import joblib
import mediapipe as mp
import numpy as np

from config import (CAMERA_INDEX, CLIP_SECONDS, CONF_THRESHOLD, DEFAULT_LANGUAGE, GROUPS,
                    LANGUAGES, MAX_GLOSSES, NONE_LABEL, OUTPUT_HTML, PREDICT_EVERY,
                    STABLE_PREDICTIONS, group_paths)
from features import frame_features, make_hands, open_camera, sequence_to_vector
from gemini_sentence import gloss_text, make_sentence

mp_draw = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands
MODE_NAME = {"words": "WORDS", "spell": "LETTERS/NUMBERS"}


class Stability:
    """A label becomes READY after STABLE_PREDICTIONS confident predictions in a row."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.label, self.count = None, 0

    def update(self, label, conf):
        if conf >= CONF_THRESHOLD and label == self.label:
            self.count += 1
        elif conf >= CONF_THRESHOLD:
            self.label, self.count = label, 1
        else:
            self.label, self.count = None, 0
        return self.label if self.count == STABLE_PREDICTIONS else None


def load_model(group):
    p = group_paths(group)
    if not os.path.exists(p["model"]):
        return None
    model = joblib.load(p["model"])
    model.n_jobs = 1
    with open(p["labels"], encoding="utf-8") as f:
        labels = json.load(f)
    return model, labels


def write_page(glosses, spelling, ready, mode, result, lang, status):
    """Browser page (OpenCV cannot draw Kannada). Reloads every second."""
    e = html.escape
    current = gloss_text(glosses) + (f"  {spelling}_" if spelling else "")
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
.mode{{color:#888;font-size:18px}} .ready{{font-size:30px;color:#6f6;min-height:40px}}
.now{{font-size:28px;color:#8fd;min-height:36px}} .st{{color:#888;font-size:18px;margin-bottom:4vh}}
.gl{{color:#999;font-size:20px}} .en{{font-size:44px;margin-top:12px}}
.tr{{font-size:60px;color:#ffd54a;margin-top:24px}} .lang{{color:#888;font-size:18px}}
table{{margin:28px auto;font-size:22px;color:#ccc;border-spacing:18px 6px}} td:first-child{{color:#777;text-align:right}}
.err{{color:#f77;font-size:16px;margin-top:20px}}</style></head><body>
<div class="mode">Mode: {MODE_NAME[mode]}</div>
<div class="ready">{("READY: " + e(ready) + "  (press ENTER)") if ready else "&nbsp;"}</div>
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
    pool = ThreadPoolExecutor(max_workers=1)      # Gemini runs in the background

    mode = modes[0]
    window = deque()
    stab = Stability()
    glosses, spelling = [], ""                    # confirmed words, letters being spelled
    ready = None                                  # recognised sign waiting for ENTER
    result, pending = None, None
    lang_codes = list(LANGUAGES)
    lang = DEFAULT_LANGUAGE
    frame_count = 0
    top_label, top_conf = NONE_LABEL, 0.0
    status = "Sign something, then press ENTER to add it"

    def page():
        write_page(glosses, spelling, ready, mode, result, lang, status)

    def commit_spelling():
        nonlocal spelling
        if spelling:
            glosses.append("#" + spelling)
            spelling = ""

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
        vec, results, hand_found = frame_features(hands, frame)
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

        # 3) classify; a stable sign becomes READY
        if frame_count % PREDICT_EVERY == 0:
            model, labels = models[mode]
            if any(found for _, _, found in window):
                x = sequence_to_vector([v for _, v, _ in window]).reshape(1, -1)
                probs = model.predict_proba(x)[0]
                best = int(np.argmax(probs))
                top_label, top_conf = labels[best], float(probs[best])
            else:
                top_label, top_conf = NONE_LABEL, 1.0
            accepted = stab.update(top_label, top_conf)
            if accepted and accepted != NONE_LABEL and accepted != ready:
                ready = accepted
                page()

        # 4) overlay
        if results.multi_hand_landmarks:
            for lms in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, lms, mp_hands.HAND_CONNECTIONS)
        view = cv2.flip(frame, 1)
        h, w = view.shape[:2]
        cv2.rectangle(view, (0, 0), (w, 130), (30, 30, 30), -1)
        draw_text(view, f"[{MODE_NAME[mode]}]  seeing: {top_label} ({top_conf:.2f})", 26, (200, 200, 200), 0.6)
        if ready:
            draw_text(view, f"READY: {ready}   (ENTER to add)", 60, (0, 255, 0), 0.9)
        else:
            draw_text(view, "READY: -", 60, (150, 150, 150), 0.9)
        draw_text(view, "Sentence: " + (gloss_text(glosses) + (f" {spelling}_" if spelling else "") or "-"), 92)
        draw_text(view, status, 120, (0, 255, 255), 0.55)
        if result:
            cv2.rectangle(view, (0, h - 75), (w, h - 28), (0, 90, 0), -1)
            draw_text(view, result["english"], h - 42, (255, 255, 255), 0.8)
        draw_text(view, "ENTER add | m mode | SPACE end word | e END | b back | c clear | l lang | q quit",
                  h - 8, (200, 200, 200), 0.45)
        cv2.imshow("Sign to Sentence", view)

        # 5) keys
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == 13:                                   # ENTER: add the READY sign
            if not ready:
                status = "Nothing ready yet - hold the sign until READY appears"
            elif mode == "spell":
                spelling += ready
                status = f"Added {ready}. Next letter, or m to go back to words"
            elif len(glosses) < MAX_GLOSSES:
                glosses.append(ready)
                status = f"Added {ready}. Next sign, or e to finish"
            ready = None
            stab.reset()                                  # same sign can become READY again (double letters)
            page()
        elif key == ord("m"):
            if len(modes) < 2:
                status = "Letters/numbers model not trained yet"
            else:
                commit_spelling()
                mode = modes[(modes.index(mode) + 1) % len(modes)]
                window.clear(); stab.reset(); ready = None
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
                glosses, ready = [], None
                status = "Building sentence with Gemini..."
            page()
        elif key == ord("b"):
            if spelling:
                spelling = spelling[:-1]
            elif glosses:
                glosses.pop()
            page()
        elif key == ord("c"):
            glosses, spelling, ready = [], "", None
            stab.reset(); status = "Cleared"; page()
        elif key == ord("l"):
            lang = lang_codes[(lang_codes.index(lang) + 1) % len(lang_codes)]
            print("Display language:", LANGUAGES[lang])
            page()

    pool.shutdown(wait=False)
    cap.release()
    hands.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
