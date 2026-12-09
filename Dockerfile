# Koru Unfurl web app. Needs an NVIDIA GPU (docker run --gpus all); torch ships its own CUDA libraries.
# Ollama runs on the host; point UNFURL_OLLAMA_URL at it.
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr libglib2.0-0 libgl1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev

# Model weights and job data live on the volume, so they survive rebuilds.
ENV HF_HOME=/data/hf \
    UNFURL_OLLAMA_URL=http://host.docker.internal:11434
VOLUME /data
EXPOSE 8484
CMD ["uv", "run", "--no-dev", "unfurl", "serve", "--host", "0.0.0.0", "--data", "/data/jobs"]
