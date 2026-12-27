FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --extra local-embed --no-install-project

COPY pcx ./pcx
RUN uv sync --frozen --no-dev --extra local-embed


FROM python:3.12-slim AS runtime

RUN groupadd --system --gid 999 pcx && useradd --system --uid 999 --gid 999 --create-home pcx

WORKDIR /app

COPY --from=builder --chown=pcx:pcx /app/.venv /app/.venv
COPY --from=builder --chown=pcx:pcx /app/pcx /app/pcx

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PCX_HOST=0.0.0.0 \
    PCX_PORT=8080 \
    PCX_TRANSPORT=streamable-http \
    FASTEMBED_CACHE_PATH=/app/model-cache \
    HF_HOME=/app/model-cache

# Pre-bake the default multilingual ONNX model so the runtime pod needs zero internet egress.
RUN mkdir -p /app/model-cache && \
    python -c "from fastembed import TextEmbedding; TextEmbedding(model_name='sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', cache_dir='/app/model-cache')" && \
    chown -R 999:999 /app/model-cache

USER 999:999

EXPOSE 8080

CMD ["pcx", "serve"]
