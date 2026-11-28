# syntax=docker/dockerfile:1
# The Showrunner app for the public demo: `showrunner serve --public` (FastAPI, the replay
# page, the recorded demo runs). Built from uv.lock with the default dependencies only:
# no dev group and none of the optional extras (no torch, no `media`/`ml`/`judge`), so it
# cannot run the local image, speech or music models; see docs/DEPLOY.md.
#
#   docker build -f deploy/Dockerfile -t showrunner-demo:local .
#
# The build context is the repository root; deploy/Dockerfile.dockerignore lets in only
# what the image needs.

FROM ghcr.io/astral-sh/uv:0.11.17 AS uv

FROM python:3.12.16-slim-bookworm AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/local/bin/python3.12 \
    UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /src
# the dependencies first (a cached layer while only the code changes)
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project
COPY kit kit
COPY studio studio
COPY evals evals
COPY serve serve
COPY examples examples
# no cache here: uv keys a local project's build on pyproject.toml alone, so a cached
# wheel would carry stale code
RUN uv sync --frozen --no-dev --no-editable --no-cache \
    && /opt/venv/bin/python -c "import importlib.util as u, sys; \
bad = [m for m in ('torch', 'diffusers', 'transformers', 'sentence_transformers', 'sklearn') \
       if u.find_spec(m)]; sys.exit(f'unwanted in the image: {bad}' if bad else 0)"

FROM python:3.12.16-slim-bookworm
RUN groupadd --system --gid 10001 showrunner \
    && useradd --system --uid 10001 --gid showrunner --home-dir /app --no-create-home \
       --shell /usr/sbin/nologin showrunner \
    && mkdir -p /app /data/runs \
    && chown showrunner:showrunner /data/runs
COPY --from=build /opt/venv /opt/venv
COPY demo/recordings /app/demo/recordings
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SHOWRUNNER_RECORDINGS=/app/demo/recordings
WORKDIR /data
USER showrunner:showrunner
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request as r; r.urlopen('http://127.0.0.1:8080/healthz', timeout=4).read()"]
# demo mode by default: recordings only, unless SHOWRUNNER_OPERATOR_TOKEN and a provider
# key are set (live runs then still need the media extra, which this image does not have)
ENTRYPOINT ["showrunner"]
CMD ["serve", "--public", "--host", "0.0.0.0", "--port", "8080", "--provider", "offline", \
     "--files", "/data/runs"]
