# TelcoGuard public demo: landing page, read-only notebook pages and live apps.
# Works on Render (see render.yaml) and any other host that runs containers.
#
#   docker build -t telcoguard-demo .
#   docker run --rm -p 7860:7860 telcoguard-demo      # then open http://localhost:7860

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Hugging Face Spaces runs containers as user 1000; use the same everywhere.
RUN useradd --create-home --uid 1000 user
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=user . .
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH

# Trains the models and exports notebooks 02-04 to static pages.
# Doing it at build time means visitors never trigger training.
# Cross-validation is capped at 2 parallel workers: each worker holds its own
# copy of the data and libraries, and free build machines have little memory.
# The results are the same, only slower (~5-10 min).
RUN LOKY_MAX_CPU_COUNT=2 python demo/build.py

# Hosts such as Render tell the app which port to use through $PORT.
ENV PORT=7860
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/healthz')"
CMD ["sh", "-c", "exec python -m uvicorn demo.server:app --host 0.0.0.0 --port \"$PORT\" --proxy-headers --forwarded-allow-ips '*'"]
