"""
config.py - All settings in one place. Every script imports from here.

Two groups, each with its own model:
  "words" - keyword signs (I, GO, FOOD ...)
  "spell" - ISL letters A-Z and numbers 0-9, used to spell names/places that
            have no trained sign (e.g. P-O-O-L, R-A-V-I)
Recognised signs are collected as glosses; Gemini turns them into a full sentence
and translates it (gemini_sentence.py).
"""
import os

# ---------------------------------------------------------------------------
# Vocabulary
# The first 15 words match the earlier version, so clips you already recorded
# in data/words/<WORD>/ are reused automatically.
# ---------------------------------------------------------------------------
WORD_SIGNS = [
    "HELLO", "HOW", "YOU", "I", "WANT", "WATER", "FOOD", "EAT",
    "HELP", "PLEASE", "THANK", "NO", "YES", "GO", "HOME",
    # new keywords for everyday sentences
    "WE", "MY", "NAME", "WHAT", "WHERE", "LIKE", "COME", "DRINK", "TODAY", "TOMORROW",
    # core everyday words (most frequent in daily conversation)
    "NEED", "KNOW", "UNDERSTAND", "FINISH", "STOP", "WAIT", "WORK", "SLEEP",
    "SORRY", "GOOD", "BAD", "MORE", "NOW", "TOILET", "SICK",
    "WHY", "OKAY", "TAKE", "KEEP",
]
LETTERS = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
DIGITS = [str(d) for d in range(10)]
NONE_LABEL = "none"                       # idle / hands visible but not signing

GROUPS = {
    "words": WORD_SIGNS + [NONE_LABEL],
    "spell": LETTERS + DIGITS + [NONE_LABEL],
}

# ---------------------------------------------------------------------------
# Recording and features
# ---------------------------------------------------------------------------
SEQ_LEN = 30                                    # every clip/window resampled to 30 frames
CLIP_SECONDS = {"words": 2.0, "spell": 1.5}     # clip length per group (keep fixed once recorded)
CLIPS_PER_CLASS = {"words": 10, "spell": 8}     # default clips per class
COUNTDOWN_SECONDS = 2                           # countdown before each clip
CAMERA_INDEX = 0                                # change to 1, 2... if the wrong camera opens

# ---------------------------------------------------------------------------
# Live demo
# ---------------------------------------------------------------------------
PREDICT_EVERY = 3          # classify every 3rd webcam frame
CONF_THRESHOLD = 0.7       # minimum probability to trust a prediction
STABLE_PREDICTIONS = 6     # same confident label 6 predictions in a row -> accept
PAUSE_SECONDS = 1.2        # hands idle this long -> finish the word being spelled
SEND_PAUSE_SECONDS = 2.5   # hands idle this long -> send the sentence to Gemini
MAX_GLOSSES = 12           # safety limit on one sentence

# ---------------------------------------------------------------------------
# Gemini (sentence building + translation)
# Set your key first:  PowerShell  $env:GEMINI_API_KEY="your-key"
#                      Linux/Mac   export GEMINI_API_KEY="your-key"
# Models are tried in order; the second is a fallback if the first fails.
# ---------------------------------------------------------------------------
GEMINI_MODELS = ["gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-4-hydrogen"]
LANGUAGES = {"kn": "Kannada", "hi": "Hindi", "ta": "Tamil", "te": "Telugu", "fr": "French"}
DEFAULT_LANGUAGE = "kn"

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")                       # data/<group>/<label>/clip_NN.mp4
SENTENCE_CACHE_PATH = os.path.join(BASE_DIR, "sentence_cache.json")
OUTPUT_HTML = os.path.join(BASE_DIR, "output.html")


def group_paths(group):
    """Feature, model and label files for one group (words or spell)."""
    return {
        "x": os.path.join(BASE_DIR, f"X_{group}.npy"),
        "y": os.path.join(BASE_DIR, f"y_{group}.npy"),
        "signers": os.path.join(BASE_DIR, f"signers_{group}.npy"),   # who signed each clip
        "model": os.path.join(BASE_DIR, f"model_{group}.pkl"),
        "labels": os.path.join(BASE_DIR, f"labels_{group}.json"),
    }
