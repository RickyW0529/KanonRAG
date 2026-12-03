# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.13.10 AS uv_bin

FROM python:3.11-slim-bookworm AS builder

COPY --from=uv_bin /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-install-project --no-dev

COPY src ./src
RUN uv sync --frozen --no-editable --no-dev

FROM python:3.11-slim-bookworm AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends libstdc++6 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 kanon \
    && useradd --system --uid 10001 --gid kanon --create-home --home-dir /home/kanon kanon

WORKDIR /app

RUN mkdir -p /app/.kanonrag && chown -R kanon:kanon /app

COPY --from=builder --chown=kanon:kanon /app/.venv /app/.venv

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

USER kanon

EXPOSE 8000

CMD ["kanonrag", "serve", "--host", "0.0.0.0", "--port", "8000"]
