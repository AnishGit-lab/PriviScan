FROM node:22.21.1-bookworm-slim
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-venv tesseract-ocr tesseract-ocr-eng \
    libglib2.0-0 libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PRIVISCAN_USE_GLINER=0 \
    PRIVISCAN_ALLOW_MODEL_DOWNLOAD=0 \
    OMP_THREAD_LIMIT=2
COPY requirements-web.txt ./
RUN pip install --no-cache-dir -r requirements-web.txt

RUN corepack enable && corepack prepare pnpm@10.18.0 --activate
COPY package.json pnpm-lock.yaml pnpm-workspace.yaml ./
COPY patches ./patches
RUN CI=1 pnpm install --frozen-lockfile
COPY . .
RUN pnpm build && chown -R node:node /app
USER node
ENV NODE_ENV=production \
    PORT=3000 \
    SCANNER_PYTHON=/app/.venv/bin/python
EXPOSE 3000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD node -e "fetch('http://127.0.0.1:'+(process.env.PORT||3000)+'/api/scanner/status').then(async r=>{const s=await r.json();process.exit(r.ok&&s.ready?0:1)}).catch(()=>process.exit(1))"
CMD ["node", "dist/index.js"]
