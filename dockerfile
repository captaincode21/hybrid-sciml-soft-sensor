FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

# Install system dependencies for scientific Python builds
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project source, saved model weights, and utilities
COPY src/ ./src/
COPY utils/ ./utils/
COPY models/ ./models/

COPY README.md .

# Expose FastAPI (8000) and Streamlit SCADA Dashboard (8501)
EXPOSE 8000 8501

# Default entrypoint launches the interactive Digital Twin SCADA Dashboard
CMD ["streamlit", "run", "src/app/dashboard.py", "--server.port=8501", "--server.address=0.0.0.0"]
