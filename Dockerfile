# syntax=docker/dockerfile:1

# ---- front end: static files for the backend to serve
FROM node:22-slim AS frontend
WORKDIR /src
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ---- backend with the front end, the model and the tuned lens
FROM ghcr.io/astral-sh/uv:0.13.5-python3.12-trixie-slim

# The image carries GPT-2 small and the tuned lens (HF_HOME), so a start needs no download.
# /data holds what the server measures at its first start: the head scores.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_DEV=1 \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/hf \
    LENS_CACHE_DIR=/data

RUN useradd --create-home --uid 1000 lens \
    && mkdir -p /app /opt/hf /data \
    && chown lens:lens /opt/hf /data

WORKDIR /app

# Dependencies first: this layer is rebuilt only when the lock file changes.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-install-project

COPY pyproject.toml uv.lock ./
COPY lens/ lens/
COPY config/ config/
COPY data/ data/
COPY library/ library/
COPY --from=frontend /src/dist frontend/dist

USER lens

# Load the model and the tuned lens once, on the CPU, through the code the server uses.
# This downloads exactly the files a start reads.
RUN python -c "from lens.model import LensModel; from lens.lenses import load_tuned_translator; load_tuned_translator(LensModel('gpt2', 'cpu'))"

# From here on Hugging Face is not asked again.
ENV HF_HUB_OFFLINE=1

VOLUME /data
EXPOSE 8700

# The first start measures the head scores before the server answers.
HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8700/api/meta', timeout=8)"]

CMD ["python", "-m", "lens", "serve"]
