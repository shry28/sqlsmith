FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY configs ./configs
COPY ui ./ui

RUN uv pip install --system ".[api,eval,ui]"

EXPOSE 8000 8501

CMD ["uvicorn", "sqlsmith.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
