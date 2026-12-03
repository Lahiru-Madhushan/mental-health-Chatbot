# Voice counsellor (server.py) for CPU hosting, e.g. a Hugging Face Docker Space.
#   docker build -t sam-voice .
#   docker run -p 7860:7860 -e GEMINI_API_KEY=... sam-voice      -> http://localhost:7860
FROM python:3.11-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch (the default Linux wheel pulls ~2 GB of CUDA libraries we do not need),
# then the app's requirements without the Windows/GPU-only NVIDIA wheels and the test tools.
COPY requirements-voice.txt /tmp/requirements-voice.txt
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && grep -v -E "^(nvidia-|pytest|httpx)" /tmp/requirements-voice.txt > /tmp/req.txt \
    && pip install --no-cache-dir -r /tmp/req.txt

# Hugging Face Spaces run the container as uid 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1 \
    WHISPER_DEVICE=cpu \
    WHISPER_MODEL=base.en \
    ALLOWED_HOSTS=.hf.space
WORKDIR /home/user/app

COPY --chown=user . .

# Bake the models and the knowledge base into the image so the app starts fast.
# The knowledge base is built from knowledge/cards only: the textbook PDFs are not licensed for public use.
RUN python scripts/download_voice.py \
    && python -c "from faster_whisper import WhisperModel; import os; WhisperModel(os.environ['WHISPER_MODEL'], device='cpu', compute_type='int8')" \
    && python build_kb.py --rebuild --no-pdfs

EXPOSE 7860
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7860"]
