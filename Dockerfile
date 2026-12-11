# Standalone Docker & Cloud Server Deployment for NeuroMix-DL
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=2

# Minimal system libraries required by RDKit
RUN apt-get update && apt-get install -y --no-install-recommends \
    libxrender1 libxext6 libexpat1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user required by Hugging Face Spaces
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

WORKDIR $HOME/app

# Install lightweight CPU-only PyTorch + PyG + RDKit for fast builds & <0.3s SMILES inference
COPY --chown=user requirements-app.txt .
RUN pip install --user --upgrade pip && \
    pip install --user torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --user -r requirements-app.txt

# Copy reusable model library, web app, and compact FP16 pretrained weights
COPY --chown=user neuromix ./neuromix
COPY --chown=user app ./app
COPY --chown=user weights ./weights
COPY --chown=user predict_smiles.py .

EXPOSE 7860
CMD ["python", "app/app.py", "--host", "0.0.0.0", "--port", "7860"]
