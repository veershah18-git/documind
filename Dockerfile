FROM python:3.12-slim

# No .pyc files; logs appear immediately; pip doesn't keep its download cache.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# CPU-only PyTorch (a few hundred MB) instead of the default build that bundles
# CUDA libraries (several GB). Our app runs a small embedding model on CPU.
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

# Copy requirements BEFORE the code: Docker caches each layer, so editing app code
# won't re-install all dependencies on every build.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake the embedding model into the image so the container starts without
# downloading anything from Hugging Face.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY . .

EXPOSE 8501
CMD ["streamlit", "run", "app.py", \
     "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]