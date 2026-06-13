# CUDA 12.1 + torch 2.5.1, Python 3.11. cu121 wheels still include Pascal
# (sm_61), so the GTX 1050 Ti is supported. Run FP32 — consumer Pascal has
# poor FP16 throughput.
FROM pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/models/hf \
    DIARIZE_IDLE_TTL=900

WORKDIR /app

# ffmpeg + libsndfile back the audio loaders pyannote uses.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .

EXPOSE 8077

# Single worker: one GPU, one resident model.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8077", "--workers", "1"]
