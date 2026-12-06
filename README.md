# ISL-Kan Translate

Real-time **Indian Sign Language → Kannada** translation on an ordinary laptop webcam.

<a href="docs/media/demo.mp4"><img src="docs/media/demo.gif" alt="ISL-Kan Translate: a hand skeleton signs DRINK, the words I WANT DRINK WATER become a sentence, and it is read out in Kannada" width="800"></a>

*20-second tour. [Full video with sound](docs/media/demo.mp4).*

Sign a few words, confirm each one, and the app builds a grammatical sentence, shows it in
Kannada (plus Hindi, Tamil, Telugu and French) and reads it aloud.

```
I  WANT  DRINK  WATER   →   "I want to drink water."   →   ನನಗೆ ನೀರು ಕುಡಿಯಬೇಕು
```

**Pipeline:** webcam → MediaPipe Hands (2 × 21 landmarks) → 88 numbers per frame, 30 frames
per sign → Random Forest (words, or letters & numbers) → signer confirms → Gemini builds the
sentence and translates it → Kannada text + speech.

## Results

Measured with `evaluate.py` on clips recorded by the team (two signers), 5-fold cross-validation:

| Model | Signs | Accuracy | Signed with the other hand* |
|---|---|---|---|
| Words | 42 words + none | 95.6% | 95.8% |
| Letters & numbers | A–Z, 0–9 + none | 92.5% | 92.2% |

\* Simulated by mirroring the test clips. The models are trained on every clip plus its mirror
image, so signers who use the other dominant hand are recognised too.

The full dashboard (per-sign scores, confusion matrix, what the model looks at) is at
`http://127.0.0.1:5000/results` while the app runs.

## Features

- Two models: everyday **words**, and **fingerspelling** (A–Z, 0–9) for names and places, with
  separate Letters and Numbers modes so look-alike signs (O/0, W/6, V/2) never get mixed up
- Three ways to add a sign: keyboard, hold-to-add, or **hands-free gestures**
  (👍 add · 👎 undo · 👍👍 make sentence)
- Sentences in **Kannada**, Hindi, Tamil, Telugu and French, with a script check so
  Kannada never comes back in another script
- **Spoken Kannada** output (gTTS)
- Live **3D view** of the tracked hands and face (three.js)
- Hand **position relative to the face and shoulders**, and mirror-image training so either hand works
- Product website, results dashboard and the research paper, all served by the app

## Setup (Windows, Python 3.10 or 3.11)

```powershell
git clone <this-repo-url>
cd <repo-folder>
py -3.11 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Set your Gemini API key (get one at https://aistudio.google.com/apikey):

```powershell
setx GEMINI_API_KEY "your-key"     # then open a new terminal
```

Without a key the app still runs, but shows the plain signed words instead of sentences.

## Run

```powershell
python app.py
```

| Page | What it is |
|---|---|
| `http://127.0.0.1:5000/` | Project website |
| `http://127.0.0.1:5000/app` | The live translator |
| `http://127.0.0.1:5000/results` | Results dashboard |
| `http://127.0.0.1:5000/paper` | Research paper (PDF) |

The camera stays off until you press **Turn on camera** on the translator page.

Options: `--camera 1` (another webcam), `--port 5001`, `--no-face` (skip face tracking on slow
laptops), `--camera-on` (start with the camera already on), `--no-browser`.

## Train on your own signs

The recorded videos are not in this repository (they are large and show the signer's face),
but the trained models are, so the app works straight after cloning. To record and retrain:

```powershell
python record_clips.py words HELLO        # record clips for one sign (or: all / missing)
python extract_keypoints.py words         # videos -> features
python train.py words                     # train the model the app uses
python evaluate.py words                  # update the results dashboard
```

Use `spell` instead of `words` for letters and numbers. The vocabulary is in `config.py`.

**Adding another signer** (so the model works for more people): the new person records with their
name, e.g. `python record_clips.py words all --signer ketan`. Their clips are saved next to the
existing ones without overwriting anything. Then re-run extract, train and evaluate; the dashboard
shows how well the model works for a person it has never seen.

## Tests

```powershell
pip install pytest
python -m pytest tests
```

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Flask server: camera loop, recognition, gestures, speech, all web pages |
| `config.py` | Vocabulary, recording and model settings |
| `features.py` | MediaPipe landmarks → normalised 88-number frame vectors |
| `record_clips.py` | Webcam clip recorder with countdown |
| `extract_keypoints.py` | Recorded clips → training features |
| `train.py` | Trains the Random Forest models |
| `evaluate.py` | Accuracy, cross-validation, confusion matrix → `results/` |
| `gemini_sentence.py` | Gloss → sentence + translations, with script validation and cache |
| `static/` | Website, translator UI, results dashboard, paper, three.js |

## Team

**K V Ketan** (1RN23AD025) · **M Prasanna** (1RN23AD064)
Guide: **Prof. Ramya B K**
Department of Artificial Intelligence & Data Science, RNS Institute of Technology, Bengaluru

## Limitations

Training and test clips were split at random and share signers and recording sessions, so accuracy
for new sessions or signers is expected to be lower.

Two signers recorded mostly different signs, so accuracy on a new signer has not been properly measured.
Signs are entered one at a time (no continuous sentence recognition yet), hands only (no facial
grammar), and new sentences need an internet connection for Gemini.
