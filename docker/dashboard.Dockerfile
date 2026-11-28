# AirBreda dashboard (Day 4 Lab 2)
#
#   docker build -t airbreda-dashboard -f docker/dashboard.Dockerfile .
#   docker run -d --name dashboard --restart unless-stopped --env-file .env -p 8000:8000 airbreda-dashboard
#
# Python 3.12 (not the course's 3.11): model.pkl was trained on 3.12, and the
# ingestion images already use 3.12 - one Python version across the system.
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1

COPY requirements-dashboard.txt .
RUN pip install --no-cache-dir -r requirements-dashboard.txt

# The model is BAKED INTO the image: this container always serves exactly the
# model it was built with - no separate model server to keep in sync (ADR-006).
COPY src/airbreda_common.py src/features.py src/predict.py src/dashboard.py ./
# model.pkl, model_card.json and findings.json (results of the offline weather experiment)
COPY model/ model/
ENV MODEL_DIR=/app/model

EXPOSE 8000

# Liveness: /model only reads the local model card, so the check never depends
# on RDS or S3 being reachable (those show up in /health instead).
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/model', timeout=4)"

# --no-access-log: every request is already logged ONCE, as JSON, by dashboard.py
CMD ["uvicorn", "dashboard:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
