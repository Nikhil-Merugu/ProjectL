FROM python:3.12.8-slim-bookworm

COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /bin/uv

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY migrations ./migrations
COPY examples ./examples

RUN uv sync --frozen --no-dev --no-editable \
    && useradd --create-home --shell /bin/bash adquant \
    && chown -R adquant:adquant /app

USER adquant

ENV PATH="/app/.venv/bin:${PATH}"

CMD ["adquant", "--help"]
