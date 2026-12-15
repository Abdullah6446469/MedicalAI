FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir . \
    && python -m clinical_ai.cli train --artifact-dir artifacts

EXPOSE 8000

CMD ["uvicorn", "clinical_ai.serve:app", "--host", "0.0.0.0", "--port", "8000"]
