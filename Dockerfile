# Local-only reproducible demo image. Build from a complete release archive/repo.
FROM node:22-bookworm-slim AS frontend
WORKDIR /web
COPY portal/frontend/package*.json ./
RUN npm ci
COPY portal/frontend/index.html portal/frontend/vite.config.js ./
COPY portal/frontend/src ./src
RUN npm run build

FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 TORCH_HOME=/opt/torch \
    CLAIMGUARD_DB=/app/runtime/claimguard_web.sqlite OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN python -m pip install torch==2.16.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install -r requirements.txt
# Pre-fetch only the incumbent's public backbone. Candidate runs are offline research.
RUN python -c "from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights; efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)"
COPY *.py ./
COPY claimguard ./claimguard
COPY portal/*.py ./portal/
COPY --from=frontend /web/dist ./portal/frontend/dist
COPY outputs/augmented ./outputs/augmented
COPY outputs/phase4 ./outputs/phase4
COPY outputs/phase6/image ./outputs/phase6/image
RUN useradd --system --uid 10001 --create-home claimguard \
    && mkdir -p /app/runtime && chown -R claimguard:claimguard /app/runtime /opt/torch
USER claimguard
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 CMD ["python","-c","import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)"]
CMD ["python","-m","uvicorn","portal.api:app","--host","0.0.0.0","--port","8000","--workers","1"]
