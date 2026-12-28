FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir \
    fastapi==0.115.12 \
    uvicorn==0.34.2 \
    httpx==0.28.1 \
    python-multipart==0.0.20 \
    Pillow==11.2.1

WORKDIR /app
COPY prompts.py quality_gate.py director_sidecar.py /app/

EXPOSE 9013
CMD ["uvicorn", "director_sidecar:app", "--host", "0.0.0.0", "--port", "9013", "--log-level", "info"]
