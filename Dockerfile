FROM python:3.11-slim

# LightGBM 用の OpenMP と ZoneInfo 用のタイムゾーンデータ
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 tzdata \
    && rm -rf /var/lib/apt/lists/*

ENV TZ=Asia/Tokyo \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml ./
COPY app ./app
COPY config ./config

RUN pip install --upgrade pip \
    && pip install --no-cache-dir -e .

CMD ["python", "-m", "app.scheduler"]
