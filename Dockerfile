# ── base ──────────────────────────────────────────────────────────────────────
# Use the official CUDA image so the container works on both CPU and GPU hosts.
# torch detects CUDA at runtime; on a CPU-only machine it falls back gracefully.
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# ── system deps ───────────────────────────────────────────────────────────────
# libgomp1  = OpenMP runtime (required by XGBoost)
# libxrender1 libxext6 = minimal X11 stubs for matplotlib Agg backend
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 \
        python3.11-dev \
        python3-pip \
        libgomp1 \
        libxrender1 \
        libxext6 \
        vim \
        git \
    && apt-get clean && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.11 /usr/bin/python3 \
    && ln -sf /usr/bin/python3.11 /usr/bin/python

# ── python deps ───────────────────────────────────────────────────────────────
WORKDIR /app
COPY requirements.txt requirements-sentiment.txt ./

# Install sentiment requirements (includes torch + all base deps via -r).
# torch is installed first so pip doesn't pull a CPU-only wheel for the rest.
RUN pip install --no-cache-dir -r requirements-sentiment.txt

# ── project code ──────────────────────────────────────────────────────────────
COPY . .

# data/ is intentionally excluded via .dockerignore — mount it at runtime.
# The HuggingFace model cache is also mounted so it survives container restarts.
VOLUME ["/app/data", "/root/.cache/huggingface"]

# ── default command ───────────────────────────────────────────────────────────
CMD ["python3", "-c", "print('Phase 2 trial prediction environment ready. Run pipeline.py, score_sentiment.py, molecular_features.py, feature_engineering.py, models/baseline_model.py, models/random_forest.py, or models/xgboost_model.py.')"]
