FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

# System libraries required by OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY exam_monitor/ ./exam_monitor/
COPY ui/ ./ui/
COPY sample_images/ ./sample_images/
COPY ui_server.py preview.py accuracy_report.py download_model.py ./

RUN mkdir -p /app/logs /app/evidence /app/output/references /app/models /app/sample_videos \
    && python download_model.py --detector

EXPOSE 8000

CMD ["sh", "-c", "uvicorn ui_server:app --host 0.0.0.0 --port ${PORT:-8000}"]
