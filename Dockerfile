# TelcoGuard public demo: landing page, read-only notebook pages and live apps.
# Works on Hugging Face Spaces (Docker SDK) and any host that runs containers.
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

# Trains the models and exports notebooks 02-04 to static pages (~2-4 min).
# Doing it at build time means visitors never trigger training.
RUN python demo/build.py

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/healthz')"
CMD ["python", "-m", "uvicorn", "demo.server:app", "--host", "0.0.0.0", "--port", "7860", "--proxy-headers", "--forwarded-allow-ips", "*"]
