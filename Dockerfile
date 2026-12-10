FROM python:3.12-slim

# Links the image to this repo on ghcr.io, which lets the repo's Actions token publish it
LABEL org.opencontainers.image.source="https://github.com/Nakul-krishna-R/Fraud-Detection-in-Financial-Transactions" \
      org.opencontainers.image.description="BankSim LightGBM fraud scoring API" \
      org.opencontainers.image.licenses="MIT"

# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src \
    MODEL_DIR=/app/models PORT=8000

WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ src/
COPY models/booster_*.txt models/threshold.json models/features.json models/serving_state.json models/

RUN useradd --create-home --uid 1000 app
USER app
EXPOSE 8000

# One worker on purpose: feature state is held in process memory.
CMD ["sh", "-c", "uvicorn banksim_fraud.api:app --host 0.0.0.0 --port ${PORT} --workers 1"]
