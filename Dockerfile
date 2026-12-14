# Development-only NYC311 API; model is mounted at runtime, never baked into the image.
FROM python:3.14-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NYC311_MODEL_DIR=/models/nyc311_dev_model_v1
WORKDIR /app
RUN groupadd --system app && useradd --system --gid app --home-dir /app app
# CPython 3.14 Linux x86-64 wheel set. Use a separately verified lock on other platforms.
COPY requirements-api-linux314.lock /app/
RUN python -m pip install --no-cache-dir --require-hashes --only-binary=:all: -r /app/requirements-api-linux314.lock && python -m pip check
COPY predict_nyc311.py nyc311_api.py /app/
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
 CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3)" || exit 1
CMD ["python", "-m", "uvicorn", "nyc311_api:app", "--host", "0.0.0.0", "--port", "8000"]
