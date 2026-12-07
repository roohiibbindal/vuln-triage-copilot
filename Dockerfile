# One image for the API and the Streamlit UI (see docker-compose.yml).
# Data and trained models are mounted from the host, not baked in.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/hf-cache

WORKDIR /app

# libgomp1: OpenMP runtime required by LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY api ./api
COPY app ./app
COPY .streamlit ./.streamlit
COPY configs ./configs
COPY scripts ./scripts
RUN pip install -e . && useradd --create-home appuser && mkdir -p /hf-cache logs && chown -R appuser /app /hf-cache
USER appuser

EXPOSE 8000 8501
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
