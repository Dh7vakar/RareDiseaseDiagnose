# ── RareDx V4 — Streamlit Docker Image ──────────────────────
# Build:  docker build -t raredx-v4 .
# Run:    docker run -p 8501:8501 -e ANTHROPIC_API_KEY=sk-... raredx-v4
# HF Spaces compatible (port 7860):
#   docker run -p 7860:7860 -e ANTHROPIC_API_KEY=sk-... raredx-v4

FROM python:3.11-slim

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Non-root user (required by Hugging Face Spaces)
RUN useradd -m -u 1000 user
WORKDIR /app

# Install Python dependencies first (Docker layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY --chown=user:user . .

# Create data directory
RUN mkdir -p /app/data && chown -R user:user /app

# Switch to non-root
USER user

# Environment
ENV DATA_DIR=/app/data
ENV PYTHONPATH=/app
ENV STREAMLIT_SERVER_PORT=8501
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0
ENV STREAMLIT_SERVER_HEADLESS=true
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
ENV STREAMLIT_THEME_BASE=dark
ENV STREAMLIT_THEME_PRIMARY_COLOR=#0EA5E9

# Streamlit config
RUN mkdir -p /app/.streamlit
COPY --chown=user:user .streamlit/config.toml /app/.streamlit/config.toml

# Expose port (8501 for standard, 7860 for HF Spaces)
EXPOSE 8501
EXPOSE 7860

# Health check
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "streamlit_app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
