# Aging Cure AI Agent System - production image
FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application
COPY config/ config/
COPY src/ src/
COPY simulations/ simulations/
COPY agents/ agents/

# Default: vertex AI (override in .env)
ENV PYTHONPATH=/app
ENV LLM_PROVIDER=vertex
CMD ["python", "-m", "src.main"]
