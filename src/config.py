"""
Central configuration. Every tunable number lives here, so evaluate.py
can later compare settings (e.g. chunk size 500 vs 800) without touching
the rest of the code.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()  # reads .env so the API key never appears in source code

BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = BASE_DIR / "data" / "chroma_db"
SAMPLE_DIR = BASE_DIR / "data" / "sample_pdfs"

COLLECTION_NAME = "documind"

# all-MiniLM-L6-v2: small (~80 MB), fast on CPU, free, runs locally.
# It truncates input beyond 256 tokens, which drives our chunk size below.
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# 800 characters is roughly 200 tokens, which fits inside MiniLM's 256-token limit.
CHUNK_SIZE = 800
# 150 characters (~19%) of overlap, so a sentence cut at a boundary
# still appears whole in the neighbouring chunk.
CHUNK_OVERLAP = 150

CANDIDATES = 50       # chunks each search method proposes before merging
RRF_K = 60            # rank-fusion smoothing
KEYWORD_WEIGHT = 2.0  # BM25 weight relative to vector search (tuned with benchmark.py)
TOP_K = 6  # how many chunks to retrieve per question (used in Stage 2)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")  # used in Stage 3
# --- Stage 3: generation settings ---
# Model name is configurable via .env because Google renames/retires models often.
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# Cosine distance above which we skip the LLM and say "not found".
# Chosen from Stage 2 data (in-PDF worst = 0.66, out-of-PDF best = 0.70);
# deliberately lenient. evaluate.py will tune it in Stage 5.
RELEVANCE_THRESHOLD = 0.80

HISTORY_TURNS = 3  # how many previous Q&A pairs the LLM sees