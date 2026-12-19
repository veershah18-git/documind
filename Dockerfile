FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf-cache

# Non-root user (UID 1000): required by Hugging Face Spaces, good practice anywhere.
RUN useradd -m -u 1000 user

WORKDIR /app

# CPU-only PyTorch (a few hundred MB) instead of the CUDA build (several GB).
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# Copy requirements BEFORE the code so code edits don't reinstall everything.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake the embedding model into the image; make it readable by the non-root user.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')" \
    && chmod -R a+rX /opt/hf-cache

COPY --chown=user . .
RUN mkdir -p data/chroma_db && chown -R user:user /app
USER user

EXPOSE 8501
CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]