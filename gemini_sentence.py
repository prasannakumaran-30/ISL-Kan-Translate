"""
gemini_sentence.py - Turn recognised sign glosses into a sentence + translations.
  ["I", "GO", "#POOL"] -> "I am going to the pool." + Kannada, Hindi ...
"#" marks a fingerspelled word. Results are cached in sentence_cache.json.
Test:  python gemini_sentence.py I GO "#POOL"
"""
import json
import os
import re
import sys

from config import GEMINI_MODELS, LANGUAGES, SENTENCE_CACHE_PATH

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


def build_prompt(glosses):
    langs = ", ".join(f'"{code}" ({name})' for code, name in LANGUAGES.items())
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
6. Translate the English sentence into {langs}, in natural everyday language and native script.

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
    try:
        with open(SENTENCE_CACHE_PATH, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _save_cache(cache):
    with open(SENTENCE_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


def make_sentence(glosses):
    """Returns {glosses, english, translations, source, error}. Never raises."""
    key = " ".join(glosses)
    cache = _load_cache()
    hit = cache.get(key)
    if hit and all(hit["translations"].get(c) for c in LANGUAGES):
        return {**hit, "glosses": list(glosses), "source": "cache", "error": None}

    error = None
    try:
        from google.genai import types
        client = _get_client()
        for model in GEMINI_MODELS:
            try:
                resp = client.models.generate_content(
                    model=model,
                    contents=build_prompt(glosses),
                    config=types.GenerateContentConfig(
                        temperature=0, response_mime_type="application/json"),
                )
                english, translations = _parse(resp.text)
                cache[key] = {"english": english, "translations": translations}
                _save_cache(cache)
                return {"glosses": list(glosses), "english": english,
                        "translations": translations, "source": model, "error": None}
            except Exception as e:
                error = f"{model}: {e}"
    except Exception as e:
        error = str(e)

    plain = " ".join(g.lstrip("#") for g in glosses).capitalize()
    return {"glosses": list(glosses), "english": plain, "translations": {},
            "source": "fallback", "error": error}


if __name__ == "__main__":
    words = sys.argv[1:] or ["I", "GO", "#POOL"]
    out = make_sentence([w.upper() for w in words])
    print("Glosses :", gloss_text(out["glosses"]))
    print("English :", out["english"], f"   [{out['source']}]")
    for code, text in out["translations"].items():
        print(f"{LANGUAGES[code]:>8}: {text}")
    if out["error"]:
        print("Error   :", out["error"])
