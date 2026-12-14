# Stage 1: Build the React frontend
FROM node:24-bookworm-slim AS frontend-builder

WORKDIR /workspace/frontend

# Copy package descriptors and configurations
COPY frontend/package*.json ./
COPY frontend/vite.config.ts ./
COPY frontend/tsconfig*.json ./
COPY frontend/eslint.config.js ./
COPY frontend/index.html ./

# Install packages
RUN npm ci

# Copy the source code and public assets
COPY frontend/public/ ./public/
COPY frontend/src/ ./src/

# Run the compilation (vite build)
RUN npm run build

# Stage 2: Build the FastAPI backend
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy backend application files
COPY app/ ./app/
COPY README.md ./README.md
COPY .env.example ./.env.example

# Copy pre-compiled frontend assets from Stage 1 into app/ui
COPY --from=frontend-builder /workspace/app/ui/ ./app/ui/

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
