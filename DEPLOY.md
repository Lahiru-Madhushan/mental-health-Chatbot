# Deploying Sam (voice counsellor) to Hugging Face Spaces

Free hosting on a Hugging Face **Docker Space** (CPU basic: 2 vCPU, 16 GB RAM). Deploys always come from the
`main` branch.

## What runs where

| Part | In the Space |
|---|---|
| Speech-to-text | faster-whisper `base.en` on CPU (set `WHISPER_MODEL=small.en` for better accuracy, slower) |
| Text-to-speech | Piper `en_US-ryan-medium` |
| Knowledge base (RAG) | built from `knowledge/cards/` during the Docker build. The textbook PDFs in `Data/` are **not** uploaded |
| Replies | Google Gemini, using the `GEMINI_API_KEY` secret |

## One-time setup

1. Create a free account at <https://huggingface.co/join>.
2. Create an access token at <https://huggingface.co/settings/tokens> with the **Write** role.
3. Log in from the project folder (paste the token when asked):

   ```
   .venv\Scripts\hf auth login
   ```

## Deploy

```
git checkout main
git pull
.venv\Scripts\python scripts/deploy_hf.py YOUR_HF_USERNAME/sam-voice --gemini-secret-from-env
```

`--gemini-secret-from-env` copies `GEMINI_API_KEY` from your local `.env` into the Space's **secrets** (never
into the code). Leave it out to add the secret yourself: Space page → **Settings** → **Variables and secrets** →
**New secret** → name `GEMINI_API_KEY`.

The script refuses to run on any branch other than `main` or with uncommitted changes, so the Space always
matches `main`. Run the same command again to redeploy after merging changes into `main`.

The first build takes about 5–10 minutes; follow it in the Space's **Logs** tab. When the status turns
**Running**, open the app at `https://YOUR_HF_USERNAME-sam-voice.hf.space` (opening this direct URL gives the
microphone fewest problems) and allow microphone access.

## Optional settings (Space → Settings → Variables)

| Variable | Default | Purpose |
|---|---|---|
| `WHISPER_MODEL` | `base.en` | `small.en` = more accurate, slower on CPU |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model |
| `PIPER_VOICE` | `en_US-ryan-medium` | Piper voice |
| `ALLOWED_HOSTS` | `.hf.space` | Sites allowed to open the WebSocket; add your own domain if you use one |

## Things to know

- **Sleeping:** a free Space sleeps after about 48 hours without visitors; the next visitor waits while it wakes.
- **No saved memory:** free Spaces have no persistent disk, so "Remember a summary" notes are lost when the Space
  restarts.
- **Public by default:** anyone with the link can talk to Sam and use your Gemini quota. Use `--private` to keep
  the Space to yourself while testing.
- **Privacy:** on Gemini's free tier, Google may use conversations to improve its products. Use a paid Gemini key
  before real people share real problems with Sam.
- **Crisis numbers:** verify the helpline numbers in `voice/prompts.py` before sharing the link.

## Test the container locally (optional, needs Docker)

```
docker build -t sam-voice .
docker run --rm -p 7860:7860 -e GEMINI_API_KEY=your-key sam-voice
```

Then open <http://localhost:7860>.
