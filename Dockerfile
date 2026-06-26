FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV UV_COMPILE_BYTECODE=1

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY models ./models

RUN uv sync --no-dev

EXPOSE 8000

CMD ["uv", "run", "uvicorn", "flight_delay_prediction.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
