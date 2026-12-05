FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=42 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed \
    HF_HUB_DISABLE_SHARED_BLOBS=1

WORKDIR /app

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
RUN python -m src.engine.tier2_semantic --prebuild --with-neural
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('base', device='cpu', compute_type='int8', download_root='/app/models/whisper')"

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=42 \
    PATH="/opt/venv/bin:$PATH" \
    PORT=8000 \
    YUBI_OFFLINE=1 \
    YUBI_TIER2_MODEL_PATH=/app/models/tier2_semantic.joblib \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed \
    HF_HUB_DISABLE_SHARED_BLOBS=1 \
    YUBI_NEURAL_MODEL=BAAI/bge-small-en-v1.5 \
    WHISPER_MODEL_SIZE=base \
    WHISPER_DOWNLOAD_ROOT=/app/models/whisper \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends make \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /bin/bash appuser

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /app/models /app/models
COPY --from=builder /app/.cache/fastembed /app/.cache/fastembed
COPY pyproject.toml requirements.txt Makefile README.md SUBMISSION.md ./
COPY src/ ./src/
COPY tests/ ./tests/

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["sh", "-c", "pytest -v && python -m src.simulator.load_generator"]
