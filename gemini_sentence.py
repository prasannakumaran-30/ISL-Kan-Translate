"""
gemini_sentence.py - Turn recognised sign glosses into a sentence + translations.
  ["I", "GO", "#POOL"] -> "I am going to the pool." + Kannada, Hindi ...
"#" marks a fingerspelled word. Results are cached in sentence_cache.json.

Every translation is checked: the Kannada text must really be in Kannada script
(Tamil must be Tamil, etc.). Wrong-script answers are retried and never cached.

Test:  python gemini_sentence.py I GO "#POOL"
"""
import json
import os
import re
import sys

from config import GEMINI_MODELS, LANGUAGES, SENTENCE_CACHE_PATH

# Unicode block of each language's script, used to catch mixed-up translations
SCRIPTS = {
    "kn": ("Kannada script, e.g. ಕನ್ನಡ", 0x0C80, 0x0CFF),
    "ta": ("Tamil script, e.g. தமிழ்", 0x0B80, 0x0BFF),
    "te": ("Telugu script, e.g. తెలుగు", 0x0C00, 0x0C7F),
    "hi": ("Devanagari script, e.g. हिन्दी", 0x0900, 0x097F),
    "ml": ("Malayalam script, e.g. മലയാളം", 0x0D00, 0x0D7F),
    "mr": ("Devanagari script, e.g. मराठी", 0x0900, 0x097F),
    "bn": ("Bengali script, e.g. বাংলা", 0x0980, 0x09FF),
    "gu": ("Gujarati script, e.g. ગુજરાતી", 0x0A80, 0x0AFF),
}
ATTEMPTS_PER_MODEL = 2

_client = None


def _get_client():
    global _client
    if _client is None:
        from google import genai
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        _client = genai.Client(api_key=key)
    return _client


def gloss_text(glosses):
    return " ".join(f"{g[1:]} (fingerspelled)" if g.startswith("#") else g for g in glosses)


def script_ok(code, text):
    """True if text is mostly written in the script expected for this language."""
    if not text:
        return False
    if code not in SCRIPTS:
        return True                                  # e.g. French: Latin letters, nothing to check
    _, lo, hi = SCRIPTS[code]
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False
    inside = sum(lo <= ord(ch) <= hi for ch in letters)
    return inside / len(letters) >= 0.8


def build_prompt(glosses, fix_note=""):
    lines = []
    for code, name in LANGUAGES.items():
        hint = f" - write it in {SCRIPTS[code][0]}" if code in SCRIPTS else ""
        lines.append(f'  "{code}": {name}{hint}')
    keys = ", ".join(f'"{code}": "..."' for code in LANGUAGES)
    return f"""You convert Indian Sign Language (ISL) glosses into natural English, then translate it.
Glosses are the signed words in signing order. ISL usually leaves out articles, auxiliary verbs,
prepositions and tense markers, and may use a different word order from English.

Rules:
1. Write ONE short, natural, grammatical English sentence with exactly the meaning of the glosses.
2. You may add only grammar words (a, an, the, am, is, are, was, will, to, at, in, do, does, ...),
   change word forms (go -> going) and reorder words.
3. Do NOT add any new content: no new people, places, objects, actions, adjectives or details.
4. Fingerspelled words are names, places or nouns. Keep them; only fix capitalisation
   (POOL -> pool, RAVI -> Ravi). Fingerspelled digits are numbers.
5. If the glosses contain WHAT, WHERE or HOW, write a question.
6. Translate the English sentence into each language below. Put each translation under its
   own key and write it in that language's own script. Do not mix up the languages:
{chr(10).join(lines)}
{fix_note}
Return only JSON in exactly this form:
{{"english": "...", "translations": {{{keys}}}}}

Glosses: {gloss_text(glosses)}"""


def _parse(text):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    data = json.loads(text)
    english = str(data.get("english", "")).strip()
    tr = data.get("translations") or {}
    if not english:
        raise ValueError("empty sentence in reply")
    return english, {code: str(tr.get(code, "")).strip() for code in LANGUAGES}


def _load_cache():
    """Load the cache and drop any entry with a translation in the wrong script
    (for example Tamil text saved as Kannada by an older version)."""
    try:
        with open(SENTENCE_CACHE_PATH, encoding="utf-8") as f:
            cache = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    good = {k: v for k, v in cache.items()
            if all(script_ok(c, (v.get("translations") or {}).get(c, "")) for c in LANGUAGES)}
    if len(good) != len(cache):
        print(f"[cache] removed {len(cache) - len(good)} saved sentence(s) with a wrong-script translation")
        _save_cache(good)
    return good


def _save_cache(cache):
    with open(SENTENCE_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


def make_sentence(glosses, use_cache=True):
    # use_cache=False is the Retry button: skip the saved answer and let Gemini vary its wording
    """Returns {glosses, english, translations, source, error}. Never raises."""
    key = " ".join(glosses)
    cache = _load_cache()
    hit = cache.get(key) if use_cache else None
    if hit and all(script_ok(c, hit["translations"].get(c, "")) for c in LANGUAGES):
        return {**hit, "glosses": list(glosses), "source": "cache", "error": None}

    error, best = None, None
    try:
        from google.genai import types
        client = _get_client()
        for model in GEMINI_MODELS:
            fix_note = ""
            for _ in range(ATTEMPTS_PER_MODEL):
                try:
                    resp = client.models.generate_content(
                        model=model,
                        contents=build_prompt(glosses, fix_note),
                        config=types.GenerateContentConfig(
                            temperature=0 if use_cache else 0.7, response_mime_type="application/json"),
                    )
                    english, translations = _parse(resp.text)
                    bad = [c for c in LANGUAGES if not script_ok(c, translations[c])]
                    if not bad:
                        cache[key] = {"english": english, "translations": translations}
                        _save_cache(cache)
                        return {"glosses": list(glosses), "english": english,
                                "translations": translations, "source": model, "error": None}
                    # keep the correct ones, blank the wrong ones, and ask again
                    best = (english, {c: (t if c not in bad else "") for c, t in translations.items()}, model)
                    names = ", ".join(LANGUAGES[c] for c in bad)
                    error = f"{model}: wrong script for {names}"
                    fix_note = (f"\nIMPORTANT: your previous answer used the wrong script for {names}. "
                                f"Each language must be written in its own script as listed above.\n")
                except Exception as e:
                    error = f"{model}: {e}"
                    break                            # API/parse error: try the next model
    except Exception as e:
        error = str(e)

    if best:                                         # partly correct: show it, but don't cache it
        english, translations, model = best
        return {"glosses": list(glosses), "english": english, "translations": translations,
                "source": model, "error": error}
    plain = " ".join(g.lstrip("#") for g in glosses).capitalize()
    return {"glosses": list(glosses), "english": plain, "translations": {},
            "source": "fallback", "error": error}


if __name__ == "__main__":
    words = sys.argv[1:] or ["I", "GO", "#POOL"]
    out = make_sentence([w.upper() for w in words])
    print("Glosses :", gloss_text(out["glosses"]))
    print("English :", out["english"], f"   [{out['source']}]")
    for code, text in out["translations"].items():
        mark = "" if script_ok(code, text) else "   <-- missing / wrong script"
        print(f"{LANGUAGES[code]:>8}: {text}{mark}")
    if out["error"]:
        print("Note    :", out["error"])
