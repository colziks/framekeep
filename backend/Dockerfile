FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1
WORKDIR /app

RUN groupadd --gid 10001 framekeep \
    && useradd --uid 10001 --gid framekeep --no-create-home framekeep \
    && install -d -o framekeep -g framekeep /data/uploads /data/artifacts

COPY pyproject.toml backend.yaml ./
COPY app ./app
COPY alembic.ini ./
COPY migrations ./migrations
RUN python -m pip install .

USER framekeep
EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port 8000"]
