"""
app.py - ISL-Kan Translate v2: web app for sign -> sentence -> Kannada.

New in v2
  * Three ways to add a sign:  Keyboard (L lock, Enter add)
                               Hold to add (keep a sign ~1.2 s and it adds itself)
                               Gestures   (thumbs-up = add, thumbs-down = undo,
                                           both thumbs-up = make sentence)
    The thumb gestures are detected from finger geometry, so they work for anyone.
  * Kannada (and Hindi/Tamil/Telugu/French) voice output via Google TTS (/tts).
  * Live 3D avatar: hand + face landmarks streamed to the browser (/stream).

Run:   python app.py            (opens http://127.0.0.1:5000)
       python app.py --camera 1 (other webcam)     python app.py --no-face (faster, no face mesh)
"""
import argparse
import hashlib
import json
import math
import os
import threading
import time
import webbrowser
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import joblib
import mediapipe as mp
import numpy as np
from flask import Flask, Response, abort, jsonify, request, send_file, send_from_directory

from config import (BASE_DIR, CAMERA_INDEX, CLIP_SECONDS, DIGITS, GROUPS, LANGUAGES, LETTERS,
                    MAX_GLOSSES, NONE_LABEL, PREDICT_EVERY, group_paths)
import features
from features import frame_features, hand_slots, make_hands, make_pose, model_frame_dim, sequence_to_vector
from gemini_sentence import gloss_text, make_sentence, script_ok

HOLD_SECONDS = 0.6      # a shown sign stays at least this long, so you can react
RECENT_COUNT = 3        # recent signs offered for quick locking
DWELL_SECONDS = 1.2     # "Hold to add": keep a sign this long and it is added
GESTURE_SECONDS = 0.8   # a thumb gesture must be held this long to count
ENTRY_MODES = ["keys", "auto", "gesture"]
# What the signer picks on the page -> (model group, signs allowed). Letters and numbers
# share one model, but each mode only allows its own signs, so O/0, W/6 and V/2 can't mix up.
UI_MODES = {"words": ("words", None),
            "letters": ("spell", set(LETTERS)),
            "numbers": ("spell", set(DIGITS))}
MODE_NAME = {"words": "Words", "letters": "Letters", "numbers": "Numbers"}
TTS_DIR = os.path.join(BASE_DIR, "tts_cache")

mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh


def load_model(group):
    p = group_paths(group)
    if not os.path.exists(p["model"]):
        return None
    model = joblib.load(p["model"])
    model.n_jobs = 1
    with open(p["labels"], encoding="utf-8") as f:
        labels = json.load(f)
    return model, labels


# ------------------------------------------------------------------ thumb gestures
def _d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def thumb_state(pts):
    """pts: 21 (x, y) image points of one hand. Returns 'up', 'down' or None."""
    w = pts[0]
    folded = all(_d(pts[tip], w) < _d(pts[pip], w) for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)))
    if not folded:
        return None
    size = _d(pts[0], pts[9]) or 1e-6
    tip, ip, mcp = pts[4], pts[3], pts[2]
    if _d(tip, pts[5]) < 0.55 * size:            # thumb not stretched out
        return None
    rise = (mcp[1] - tip[1]) / size               # image y grows downwards
    if rise > 0.6 and tip[1] < ip[1] < mcp[1]:
        return "up"
    if rise < -0.6 and tip[1] > ip[1] > mcp[1]:
        return "down"
    return None


def detect_gesture(hand_pts):
    states = [thumb_state(p) for p in hand_pts]
    if len(states) == 2 and states[0] == states[1] == "up":
        return "both_up"
    if "up" in states:
        return "up"
    if "down" in states:
        return "down"
    return None


class Engine:
    """Camera + recognition loop in a background thread; the web page reads its state."""

    def __init__(self, camera, use_face=True, camera_on=False):
        self.models = {g: load_model(g) for g in GROUPS}
        self.modes = [m for m, (g, _) in UI_MODES.items() if self.models.get(g)]
        if not self.modes:
            raise SystemExit("No trained model. Run: python extract_keypoints.py words  then  python train.py words")
        self.camera, self.use_face = camera, use_face
        self.camera_on = camera_on                   # the webcam opens only after the user turns it on
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.mode = self.modes[0]
        self.entry = "keys"
        self.window = deque()
        self.shown, self.shown_since = None, 0.0
        self.recent, self.locked = [], None
        self.glosses, self.spelling = [], ""
        self.pending, self.result, self.history = None, None, []
        self.auto_block = None                       # hold-to-add: sign already added, wait for a change
        self.g_cur, self.g_since, self.g_fired = None, 0.0, False
        self.flash = None                            # last action, shown briefly in the UI
        self.status = "Turn on the camera to start." if not camera_on else "Sign in front of the camera."
        self.jpeg, self.pose_json, self.hand_found, self.camera_ok = None, None, False, None
        self.face_ok = False

    # ------------------------------------------------------------ camera loop
    def start(self):
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        hands = make_hands()
        # body (nose + shoulders) only if a trained model uses hand-position features
        pose = make_pose() if any(m and model_frame_dim(m[0]) > 84 for m in self.models.values()) else None
        face = None
        if self.use_face:
            try:
                face = mp_face.FaceMesh(max_num_faces=1, refine_landmarks=False,
                                        min_detection_confidence=0.5, min_tracking_confidence=0.5)
            except Exception as e:                   # face mesh is optional
                print("[warn] face mesh unavailable:", e)
        while True:
            while not self.camera_on:                # camera off: wait for the user
                time.sleep(0.1)
            cap = features.open_camera(self.camera)
            if not cap.isOpened():
                with self.lock:
                    self.camera_ok, self.camera_on = False, False
                    self.status = "The webcam could not be opened. Close other camera apps, or run: python app.py --camera 1"
                continue
            self.camera_ok = True
            with self.lock:
                self.status = "Sign in front of the camera."
            self._run_camera(cap, hands, pose, face)
            cap.release()
            with self.lock:                          # camera turned off: clear everything live
                self.jpeg, self.hand_found, self.face_ok = None, False, False
                self.window.clear()
                self.shown, self.locked, self.auto_block, self.g_cur = None, None, None, None
                self.status = "Camera is off. Turn it on to continue."
            self.pose_json = json.dumps({"hands": [], "face": None, "gesture": None, "gp": 0, "off": True})

    def _run_camera(self, cap, hands, pose, face):
        face_pts, n = None, 0
        while self.camera_on:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            now = time.time()
            n += 1
            vec, results, found = frame_features(hands, frame, pose)
            if face is not None and n % 2 == 0:      # face mesh every 2nd frame (saves CPU)
                fr = face.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                face_pts = ([[round(l.x, 4), round(l.y, 4), round(l.z, 4)] for l in fr.multi_face_landmarks[0].landmark]
                            if fr.multi_face_landmarks else None)
            hand_list = []
            for label, lms in hand_slots(results).items():   # same left/right slots as the model uses
                if lms is not None:
                    hand_list.append({"label": label,
                                      "pts": [[round(l.x, 4), round(l.y, 4), round(l.z, 4)] for l in lms.landmark]})
            with self.lock:
                self.window.append((now, vec, found))
                while now - self.window[0][0] > CLIP_SECONDS[self.group]:
                    self.window.popleft()
                self.hand_found = found
                self.face_ok = face_pts is not None
                self._check_pending()
                gesture = self._gestures([[p[:2] for p in h["pts"]] for h in hand_list], now)
                if n % PREDICT_EVERY == 0 and not gesture:
                    self._predict(now)
                self._auto_add(now)
                g_prog = min(1.0, (now - self.g_since) / GESTURE_SECONDS) if self.g_cur and not self.g_fired else 0.0
            self.pose_json = json.dumps({"hands": hand_list, "face": face_pts,
                                         "gesture": gesture, "gp": round(g_prog, 2)})
            ok, buf = cv2.imencode(".jpg", cv2.flip(frame, 1), [cv2.IMWRITE_JPEG_QUALITY, 72])
            if ok:
                self.jpeg = buf.tobytes()

    @property
    def group(self):
        """Which trained model the current mode uses: "words" or "spell"."""
        return UI_MODES[self.mode][0]

    # ------------------------------------------------------------ recognition
    def _predict(self, now):
        model, labels = self.models[self.group]
        if any(f for _, _, f in self.window):
            x = sequence_to_vector([v for _, v, _ in self.window], model_frame_dim(model)).reshape(1, -1)
            proba = model.predict_proba(x)[0]
            allowed = UI_MODES[self.mode][1]
            if allowed is not None:                  # letters only / numbers only
                proba = np.array([p if (lb in allowed or lb == NONE_LABEL) else 0.0
                                  for p, lb in zip(proba, labels)])
            pred = labels[int(np.argmax(proba))]
        else:
            pred = NONE_LABEL
        pred = None if pred == NONE_LABEL else pred
        if pred != self.shown and (self.shown is None or now - self.shown_since >= HOLD_SECONDS):
            self.shown, self.shown_since = pred, now
            if pred != self.auto_block:
                self.auto_block = None
            if pred:
                if pred in self.recent:
                    self.recent.remove(pred)
                self.recent.insert(0, pred)
                del self.recent[RECENT_COUNT:]

    def _auto_add(self, now):
        if (self.entry == "auto" and self.shown and self.shown != self.auto_block
                and now - self.shown_since >= DWELL_SECONDS):
            self._add(self.shown)
            self.auto_block = self.shown

    def _gestures(self, hand_pts, now):
        """Thumb gestures (gesture mode only). Returns the gesture currently visible, if any."""
        if self.entry != "gesture":
            self.g_cur = None
            return None
        g = detect_gesture(hand_pts) if hand_pts else None
        if g != self.g_cur:
            self.g_cur, self.g_since, self.g_fired = g, now, False
        elif g and not self.g_fired and now - self.g_since >= GESTURE_SECONDS:
            self.g_fired = True
            if g == "up":
                self._add(self.locked or self.shown or (self.recent[0] if self.recent else None))
                self.locked = None
            elif g == "down":
                self._back()
            elif g == "both_up":
                self._end()
        return g

    def _check_pending(self):
        if self.pending is not None and self.pending.done():
            self.result, self.pending = self.pending.result(), None
            # last line of defence: never show or speak a translation in the wrong script
            tr = self.result.get("translations") or {}
            self.result["translations"] = {c: (t if script_ok(c, t) else "") for c, t in tr.items()}
            self.history.insert(0, self.result)
            del self.history[12:]
            ok = self.result["source"] != "fallback"
            self.status = "Sentence ready." if ok else "Gemini did not respond, so the signed words are shown instead."
            print(f"{gloss_text(self.result['glosses'])} -> {self.result['english']} [{self.result['source']}]")

    # ------------------------------------------------------------ editing helpers
    def _commit_spelling(self):
        if self.spelling:
            self.glosses.append("#" + self.spelling)
            self.spelling = ""

    def _add(self, sign):
        if not sign:
            self.status = "Nothing to add yet. Hold the sign until it shows."
            return
        if self.group == "spell":
            self.spelling += sign
            self.status = f"Added {sign}."
        elif len(self.glosses) < MAX_GLOSSES:
            self.glosses.append(sign)
            self.status = f"Added {sign}."
        self.flash = {"t": time.time(), "what": "add", "sign": sign}

    def _back(self):
        if self.spelling:
            self.spelling = self.spelling[:-1]
        elif self.glosses:
            self.glosses.pop()
        self.status = "Removed the last sign."
        self.flash = {"t": time.time(), "what": "back"}

    def _end(self):
        self._commit_spelling()
        if not self.glosses:
            self.status = "Add at least one sign first."
        elif self.pending is not None:
            self.status = "Still building the previous sentence."
        else:
            self.pending = self.pool.submit(make_sentence, list(self.glosses))
            self.glosses, self.locked = [], None
            self.recent.clear()
            self.status = "Building the sentence…"
        self.flash = {"t": time.time(), "what": "end"}

    def _lock_sign(self, sign):
        if sign:
            self.locked = sign
            self.status = f"Locked {sign}. Press Enter to add it."
        else:
            self.status = "Nothing to lock yet. Hold the sign until it shows."

    # ------------------------------------------------------------ actions from the page
    def act(self, action, arg=None):
        with self.lock:
            if action == "lock":
                if self.locked:
                    self.locked, self.status = None, "Unlocked."
                else:
                    self._lock_sign(self.shown)
            elif action == "lock_recent":
                i = int(arg or 0)
                self._lock_sign(self.recent[i] if 0 <= i < len(self.recent) else None)
            elif action == "add":
                if self.locked:
                    self._add(self.locked)
                    self.locked = None
                elif self.entry != "keys" and self.shown:
                    self._add(self.shown)
                else:
                    self.status = "Lock a sign first (L), then add it."
            elif action == "mode":
                target = arg if arg in self.modes else self.modes[(self.modes.index(self.mode) + 1) % len(self.modes)]
                if len(self.modes) < 2:
                    self.status = "The letters & numbers model is not trained yet."
                elif target != self.mode:
                    if UI_MODES[target][0] != self.group:
                        self._commit_spelling()      # letters <-> numbers keeps the same word going
                    self.mode = target
                    self.window.clear(); self.recent.clear()
                    self.shown, self.locked, self.auto_block = None, None, None
                    self.status = f"{MODE_NAME[target]}."
            elif action == "camera":
                self.camera_on = (arg == "on") if arg in ("on", "off") else not self.camera_on
                if self.camera_on:
                    self.camera_ok, self.status = None, "Starting the camera…"
            elif action == "entry":
                if arg in ENTRY_MODES:
                    self.entry = arg
                    self.locked, self.auto_block, self.g_cur = None, self.shown, None
                    self.status = {"keys": "Keyboard: L to lock, Enter to add.",
                                   "auto": "Hold a sign steady and it adds itself.",
                                   "gesture": "Thumbs-up adds, thumbs-down undoes, both thumbs-up makes the sentence."}[arg]
            elif action == "space":
                self._commit_spelling(); self.status = "Word finished."
            elif action == "end":
                self._end()
            elif action == "back":
                self._back()
            elif action == "clear":
                self.glosses, self.spelling, self.locked = [], "", None
                self.recent.clear()
                self.status = "Cleared."

    def state(self):
        with self.lock:
            now = time.time()
            prog = 0.0
            if self.entry == "auto" and self.shown and self.shown != self.auto_block:
                prog = min(1.0, (now - self.shown_since) / DWELL_SECONDS)
            return {
                "mode": self.mode, "group": self.group, "modes": self.modes, "mode_names": MODE_NAME, "entry": self.entry,
                "seeing": self.shown, "locked": self.locked, "recent": self.recent, "hold": round(prog, 2),
                "glosses": [{"text": g.lstrip("#"), "spelled": g.startswith("#")} for g in self.glosses],
                "spelling": self.spelling, "status": self.status, "pending": self.pending is not None,
                "result": self.result, "history": self.history[:8], "flash": self.flash,
                "camera_on": self.camera_on, "camera_ok": self.camera_ok, "hand_found": self.hand_found, "face_ok": self.face_ok,
                "languages": LANGUAGES, "gemini_key": bool(os.environ.get("GEMINI_API_KEY")),
            }


# ---------------------------------------------------------------- web server
app = Flask(__name__)
app.json.sort_keys = False          # keep language order (Kannada first)
STATIC = os.path.join(BASE_DIR, "static")
engine = None


@app.route("/")
def landing():
    return send_from_directory(STATIC, "landing.html")


@app.route("/app")
def index():
    return send_from_directory(STATIC, "index.html")


@app.route("/results")
def results_page():
    return send_from_directory(STATIC, "results.html")


@app.route("/results/data")
def results_data():
    """Numbers written by evaluate.py, one entry per group that has been evaluated."""
    out = {}
    for group in GROUPS:
        path = os.path.join(BASE_DIR, "results", f"results_{group}.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                out[group] = json.load(fh)
    return jsonify(out)


@app.route("/paper")
def paper():
    path = os.path.join(STATIC, "paper.pdf")
    if not os.path.exists(path):
        abort(404)
    return send_file(path, mimetype="application/pdf")


@app.route("/static/<path:name>")
def static_file(name):
    return send_from_directory(STATIC, name)


@app.route("/video")
def video():
    def stream():
        last = None
        while True:
            frame = engine.jpeg
            if frame is not None and frame is not last:
                last = frame
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            time.sleep(0.03)
    return Response(stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/stream")
def stream():
    """Server-sent events: hand + face landmarks for the 3D avatar (~20 per second)."""
    def gen():
        last = None
        while True:
            pkt = engine.pose_json
            if pkt is not None and pkt is not last:
                last = pkt
                yield f"data: {pkt}\n\n"
            time.sleep(0.04)
    return Response(gen(), mimetype="text/event-stream", headers={"Cache-Control": "no-cache"})


@app.route("/meta")
def meta():
    """Connection lists for drawing the hand skeleton and face wireframe."""
    return jsonify({
        "hand": sorted([list(c) for c in mp_hands.HAND_CONNECTIONS]),
        "face_mesh": sorted([list(c) for c in mp_face.FACEMESH_TESSELATION]),
        "face_contours": sorted([list(c) for c in mp_face.FACEMESH_CONTOURS]),
    })


@app.route("/tts")
def tts():
    """Spoken audio for a sentence (Google TTS, cached as mp3)."""
    text = (request.args.get("text") or "").strip()[:400]
    lang = request.args.get("lang", "kn")
    if not text or (lang not in LANGUAGES and lang != "en"):
        abort(400)
    if lang != "en" and not script_ok(lang, text):
        # e.g. Tamil letters sent to the Kannada voice: it would only make strange sounds
        return jsonify({"error": "text is not in the script of this language"}), 422
    os.makedirs(TTS_DIR, exist_ok=True)
    path = os.path.join(TTS_DIR, hashlib.sha1(f"{lang}|{text}".encode("utf-8")).hexdigest() + ".mp3")
    if not os.path.exists(path):
        try:
            from gtts import gTTS
            gTTS(text=text, lang=lang).save(path)
        except Exception as e:
            if os.path.exists(path):
                os.remove(path)
            return jsonify({"error": str(e)}), 502
    return send_file(path, mimetype="audio/mpeg")


@app.route("/state")
def state():
    return jsonify(engine.state())


@app.route("/action", methods=["POST"])
def action():
    data = request.get_json(force=True, silent=True) or {}
    engine.act(data.get("action"), data.get("arg"))
    return jsonify(engine.state())


def main():
    global engine
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX)
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--no-face", action="store_true", help="skip the face mesh (faster on slow laptops)")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--camera-on", action="store_true", help="turn the webcam on at start instead of waiting for the button")
    args = parser.parse_args()
    if not os.environ.get("GEMINI_API_KEY"):
        print("[warn] GEMINI_API_KEY not set - sentences will show the plain signed words only")
    engine = Engine(args.camera, use_face=not args.no_face, camera_on=args.camera_on)
    engine.start()
    url = f"http://127.0.0.1:{args.port}"
    print(f"ISL-Kan Translate running at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=args.port, threaded=True, debug=False)


if __name__ == "__main__":
    main()
