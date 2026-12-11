FROM python:3.11-slim

WORKDIR /app

# Install minimal system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first for layer caching
COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt "uvicorn>=0.29.0" "streamlit>=1.30.0" "flwr>=1.7.0"

# Copy project source and create non-root runtime user
COPY . .
RUN useradd -m -u 10001 qelvari && \
    mkdir -p /app/data /app/results/checkpoints && \
    chown -R qelvari:qelvari /app

USER qelvari

EXPOSE 8000 8501 9092

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
