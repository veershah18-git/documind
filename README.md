# DocuMind: RAG Chatbot with Source Citations

DocuMind answers questions from your own PDFs and shows **which file and page** each answer came from. If the answer isn't in the documents, it says so instead of guessing.

---
title: DocuMind
emoji: 📄
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8501
pinned: false
---
## Features

- Upload multiple PDFs; each is split into chunks, embedded and indexed in ChromaDB
- Answers grounded only in retrieved passages, with **file name and page citations**
- **"Not found" fallback** using a two-layer check (distance gate + LLM refusal rule)
- Session chat history with follow-up question support
- Sidebar to manage documents (add, delete, restrict search to selected files)
- "View retrieved passages" expander for transparent, verifiable answers
- 20-question evaluation script reporting accuracy, retrieval hit rate, citation accuracy and refusal accuracy
- Docker support

## Architecture

```mermaid
flowchart LR
  subgraph Ingestion
    A[PDF upload] --> B[Extract text per page]
    B --> C["Chunk: 800 chars, 150 overlap"]
    C --> D[MiniLM embeddings]
    D --> E[(ChromaDB)]
  end
  subgraph Query
    Q[Question] --> QE[Embed question]
    QE --> R[Top-6 hybrid search: vectors + BM25]
    R --> G{Best distance under 0.80?}
    G -- no --> NF[Not found]
    G -- yes --> P[Prompt with excerpts and history]
    P --> L[Gemini]
    L --> V{Reply is NOT_FOUND?}
    V -- yes --> NF
    V -- no --> ANS[Answer with file and page citations]
  end
  E --> R
```

## Tech Stack

| Layer | Choice | Why |
|---|---|---|
| UI | Streamlit | Fast to build, built-in chat components |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` | Free, local, small, 256-token input limit |
| Vector store | ChromaDB (persistent, cosine) | No server needed, metadata filtering |
| LLM | Google Gemini API (free tier) | Free access, fast, via `google-genai` |
| PDF parsing | pypdf | Page-level text extraction |

## Design Decisions

| Decision | Choice | Reasoning |
|---|---|---|
| Chunk size | 800 characters (~200 tokens) | Fits MiniLM's 256-token limit; longer text would be silently truncated |
| Overlap | 150 characters (~19%) | A sentence cut at a boundary still appears whole in the neighbouring chunk |
| Chunking unit | Per page | Every chunk has exactly one correct page number, so citations are reliable |
| Top-k | 6 | Enough context without flooding the prompt |
| Temperature | 0 | Factual Q&A should be deterministic |
| Citations | Model cites `[n]`; code maps `n` to file and page | The model cannot invent page numbers |
| Not-found logic | Distance threshold 0.80 plus `NOT_FOUND` rule in the prompt | Distance alone fails on near-topic questions; the prompt alone wastes API calls on unrelated ones |

## Evaluation

`python evaluate.py` runs 20 questions (15 answerable, 5 not in the document) through the same pipeline the UI uses.

| Metric | Result |
|---|---|
| Overall accuracy | 20/20 |
| Answer accuracy (answerable) | 15/15 |
| Retrieval hit rate (right page in top 4) | 15/15 |
| Citation accuracy | 15/15 |
| Refusal accuracy (unanswerable) | 5/5 |

*Note: this is a small, demo-scale test on a single sample handbook (`data/sample_pdfs/AIML401_Course_Handbook.pdf`) with keyword-based answer matching. It shows the pipeline works end to end; it is not a general accuracy claim. Add your own questions to `tests/eval_questions.json`.*

The script also prints a threshold sweep (computed from stored distances, no extra API calls) used to choose the 0.80 distance gate.

## Setup

**Requirements:** Python 3.10 to 3.12 (3.13+ may lack prebuilt wheels for some dependencies) and a free [Gemini API key](https://aistudio.google.com).

```bash
git clone https://github.com/<your-username>/documind.git
cd documind

python -m venv venv
# Windows PowerShell:  venv\Scripts\Activate.ps1
# macOS / Linux:       source venv/bin/activate

pip install -r requirements.txt

cp .env.example .env          # Windows: copy .env.example .env
# edit .env and set GEMINI_API_KEY
```

Run the app:

```bash
streamlit run app.py
```

Run the evaluation:

```bash
python evaluate.py              # add --delay 6 if you hit free-tier rate limits
```

### Docker

```bash
docker build -t documind .
docker run --rm -p 8501:8501 --env-file .env -v documind_data:/app/data/chroma_db documind
```

Open http://localhost:8501. The API key is passed at run time and is never stored in the image.

## Project Structure

```
documind/
├── app.py                  # Streamlit UI
├── evaluate.py             # 20-question evaluation
├── src/
│   ├── config.py           # all tunable settings
│   ├── ingestion.py        # PDF -> chunks -> embeddings -> ChromaDB
│   ├── retrieval.py        # question -> top-k chunks
│   └── generation.py       # prompt, Gemini call, not-found logic, citations
├── tests/eval_questions.json
├── data/sample_pdfs/
├── Dockerfile
├── requirements.txt
└── .env.example
```

## Screenshots

| Answer with citation | Not-found fallback |
|---|---|
| ![Answer](assets/chat-answer.png) | ![Not found](assets/not-found.png) |

![Sidebar with multiple documents](assets/sidebar.png)

## Limitations and Future Work

- **Scanned PDFs** contain no text layer and are skipped; adding OCR (e.g. Tesseract) would fix this.
- **Follow-up questions** are retrieved using only the current question; rewriting them into standalone questions with the LLM would improve this.
- **Shared index:** all users of one deployment share one vector store; per-user collections would be needed for multi-user hosting.
- **Evaluation** uses keyword matching on a small set; an LLM-as-judge and a larger, more varied test set would be more rigorous.
- Possible upgrades: hybrid search (BM25 + vectors), a cross-encoder re-ranker, streaming responses.

## License

MIT
## Many PDFs and benchmarking

- `python ingest_folder.py path/to/pdfs` indexes a whole folder. Bad or scanned files are listed at the end.
- `python benchmark.py dev-v2.0.json` tests retrieval on SQuAD 2.0 (needs `pip install reportlab`).
- Unseen half, quantized MiniLM: answer in top 6 for 93.8% (vector-only: 89.0%, top 4: 84.3%). This measures retrieval, not final answers.
