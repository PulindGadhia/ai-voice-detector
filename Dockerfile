FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/models \
    DATA_DIR=/app/data \
    TOKENIZERS_PARALLELISM=false \
    TORCH_NUM_THREADS=2 \
    OMP_NUM_THREADS=2

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
# Keep the CPU wheel; the requirements install recognizes this matching version.
RUN pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Separate model artifacts from UI/source changes to reuse this large build layer.
COPY detect.py preload_model.py ./
RUN python preload_model.py
ENV HF_HUB_OFFLINE=1
COPY . .
RUN mkdir -p /app/data /app/uploads/audio
EXPOSE 8000
CMD ["gunicorn", "--config", "gunicorn.conf.py", "app:app"]
