FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[gcs]"

# Traffic, state and feedback live in /app/data (a volume)
RUN useradd --create-home --uid 1000 soc && mkdir -p /app/data && chown soc /app/data
USER soc

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/api/health')"

CMD ["soc", "serve", "--host", "0.0.0.0", "--port", "8501"]
