FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1
WORKDIR /app

RUN groupadd --gid 10001 framekeep \
    && useradd --uid 10001 --gid framekeep --no-create-home framekeep \
    && install -d -o framekeep -g framekeep /data/uploads /data/artifacts

COPY pyproject.toml ml.yaml ./
COPY ml_app ./ml_app
RUN python -m pip install .

USER framekeep
EXPOSE 8001
CMD ["uvicorn", "ml_app.main:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1"]
