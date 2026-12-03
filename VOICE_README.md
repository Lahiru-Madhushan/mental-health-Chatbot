# Sam – real-time voice counsellor (English first)

Talk out loud to an animated male avatar. Speech is transcribed **locally**, replies come from **Gemini**, and the voice is synthesised **locally**. Your original Flask text bot (`app.py`) is untouched.

```
Browser: mic -> Silero VAD (local) -> WebSocket ........................ avatar + lip-sync <- audio
Server : faster-whisper (STT) -> LangGraph [safety -> RAG -> Gemini stream] -> Piper (TTS, per sentence)
```

## Setup (PowerShell, from this folder)

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements-voice.txt

python scripts\check_gemini.py      # tests your key, picks backend + fastest model -> put the 2 lines in .env
python build_kb.py                  # builds chroma_db from knowledge\cards + Data\*.pdf (first run downloads the embedding model)
uvicorn server:app --host 127.0.0.1 --port 8000
```
Open http://localhost:8000 and press **Start conversation**. The first start downloads the Whisper model and the Piper male voice (`en_US-ryan-medium`).

`.env` (already created, git-ignored):
```
GEMINI_API_KEY=...
# from check_gemini.py:
# GEMINI_BACKEND=vertex        (only for a Cloud project with Vertex AI + billing; AI Studio keys, even AQ. ones, need nothing)
# GEMINI_MODEL=gemini-3.5-flash-lite
```
**Try the UI with no models or key at all:** `$env:VOICE_FAKE="1"; uvicorn server:app --port 8000` (fake voice, fake replies).

## Latency: what is already done, and the knobs
Already: browser-side VAD, raw PCM over WebSocket, greedy Whisper decoding, one local embedding per turn, Gemini streaming with thinking turned off, the first sentence/clause goes to TTS while Gemini is still writing, per-sentence audio streaming, cached greeting, warm-up of every model and the Gemini connection at startup, barge-in (talk over it and it stops), and merging of mid-thought pauses.

The page's *Privacy & performance* panel shows the live breakdown (hear / retrieve / AI first words / voice ready / you-stopped-to-first-sound).

| Want it faster | Do this |
|---|---|
| Faster transcription | NVIDIA GPU (auto-detected), or `WHISPER_MODEL=base.en` |
| Faster first words | `GEMINI_MODEL=<flash-lite model>` from `check_gemini.py` |
| Quicker voice | `PIPER_LENGTH_SCALE=0.9` (also speaks faster) |
| Respond sooner after you stop | lower `redemptionMs` in `static/voice.js` (550 ms; too low cuts you off mid-thought) |
| Echo / false interruptions | wear headphones |

## Safety design
* `voice/safety.py` runs on every turn (no latency). **High risk** -> a fixed, vetted crisis reply (1926, 1333, 1990, 119) is spoken and a banner appears; Gemini is not involved. **Elevated** (hopelessness, negated or third-person mentions) -> Gemini answers with a safety addendum that asks directly and stays present.
* Run `python tests/crisis_eval.py` after any change; extend `tests/crisis_cases.json` with a counsellor. The embedding hint (`--embed`) only ever raises *none -> elevated*, and its threshold is **uncalibrated**.
* **Verify every helpline number** in `voice/prompts.py` before real use (1926 and 1333 were checked against public listings; Sumithrayo's number came from your original prompt).
* Privacy: only conversation text goes to Gemini, with phone numbers/emails/NIC numbers stripped (`voice/privacy.py`). Free-tier Gemini data may be used by Google; check the terms. Memory is opt-in, stored locally as one short summary per user (`data/memory.db`), and deletable from the page.
* This is a supportive companion, not a therapist. Get a counsellor to review `knowledge/cards/core.md` and the prompts before putting it in front of real users.

## Files
```
server.py              FastAPI + WebSocket, turn orchestration, barge-in, memory
voice/graph.py         the per-turn LangGraph (understand -> crisis | retrieve -> respond)
voice/{stt,tts,llm,knowledge,safety,prompts,session,memory,chunker,privacy,config,fakes}.py
static/voice.{html,css,js}, avatar.js, avatar-male.svg, vendor/vad/   page, avatar engine, local Silero VAD
knowledge/cards/core.md   19 starter technique cards (write more!)
build_kb.py            indexes cards + Data/*.pdf into chroma_db  (--exclude <pdf>, --rebuild, --no-pdfs)
tests/                 pytest (41 tests) + crisis_eval.py
```
Run tests: `pytest`

## Adding Sinhala later
Every stage is a swappable module taking a language: STT (fine-tuned Whisper / MMS), TTS (MMS-TTS or a fine-tuned VITS voice), prompts, cards (`bge-m3`/MiniLM are already multilingual) and the crisis phrases in `safety.py`. The graph gains a language-detect node and routes on it.
