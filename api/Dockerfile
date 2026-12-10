FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/root/.cache/huggingface

WORKDIR /app

COPY api/requirements.txt ./requirements.txt

# Install CPU-only PyTorch first to avoid pulling large CUDA packages
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

COPY process_ai/__init__.py ./process_ai/__init__.py
COPY process_ai/*.py ./process_ai/
COPY process_ai/training ./process_ai/training
COPY api ./api

RUN mkdir -p /app/process_ai/data/raw \
             /app/process_ai/data/processed \
             /app/process_ai/data/outputs \
             /app/process_ai/models \
             /app/process_ai/logging

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
