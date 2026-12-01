# OmniDoc Agentic RAG

A full-stack **Multimodal Agentic RAG application** built with **LangGraph, FastAPI, React + TypeScript, Pinecone, BM25 Hybrid Search, Reciprocal Rank Fusion (RRF), Unstructured + Tesseract OCR, Groq, Ollama (`qwen3-vl:2b-instruct`), and Tavily**.

---

## Key Features

- **Multimodal PDF Ingestion (Photo OCR + Tables + Text)**: Uploads `.pdf` documents using `unstructured` (`hi_res` + Poppler + **Tesseract OCR**) with a `pypdf`/`pdf2image` fallback, extracting text, HTML tables, image OCR text, and PDF page numbers.
- **Hybrid Search (`70/30`) + RRF Reranking**: Combines Pinecone dense vector search (`k=2`, HuggingFace `all-MiniLM-L6-v2` 384-dim) and `BM25Retriever` (`k=3`) via `EnsembleRetriever`, plus Multi-Query **Reciprocal Rank Fusion (`k=60`)** for higher-accuracy retrieval.
- **Human-in-the-Loop LangGraph Interrupt**: Probes the private knowledge base first; when relevant documents are found, pauses via LangGraph `interrupt()` and lets the user choose **Hybrid Search (Fast)** or **Hybrid Search + RRF Reranking (Accurate)**.
- **Dual LLM Mode (Cloud API or Local)**: Switch between **Groq Cloud API** and **Local Ollama (`qwen3-vl:2b-instruct`)** directly in the UI (locked per turn during an interrupt).
- **Fail-Closed Grading & Tavily Web Fallback**: Grades retrieved evidence conservatively (`weak` on errors or low relevance) and falls back to **Tavily** live web search with query rewriting when private KB evidence is insufficient.
- **React + TypeScript Frontend**: Clean 3-column interface featuring provider toggle, inline search-mode interrupt prompt, live LangGraph trace sidebar, page-numbered citations, and PDF upload modal.

---

## Architecture & Workflow

```text
Question + Model Mode (Groq API / Local Ollama qwen3-vl:2b-instruct)
   ↓
[1] Route Question
   ├── Greeting / casual chat ─────────────→ Direct Answer
   │
   └── Knowledge / document question
                ↓
[2] Fast KB Probe (Hybrid Search: Pinecone Vector k=2 + BM25 k=3, 70/30 weights)
   ├── No matching docs / Weak evidence ──→ [4] Tavily Web Search
   │                                              ↓
   └── Relevant KB docs found             [5] Grade Web Evidence
                ↓                            ├── GOOD → Answer from Web
[3] LangGraph Interrupt (Ask User)           └── WEAK → Rewrite & Retry / Fallback
   ├── Hybrid Search (Fast) ──────────────→ Multimodal KB Answer (with page citations)
   └── Hybrid Search + RRF Reranking
         (Multi-Query + RRF k=60) ────────→ Grade KB → Multimodal KB Answer
```

---

## Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| Agent Workflow | LangGraph (`MemorySaver` + `interrupt`) | Routing, KB probe, human search-mode choice, web fallback |
| Cloud LLM | Groq (`llama-3.1-8b-instant`) / OpenRouter (`openrouter/free`) | Fast API & free-model routing, grading, and generation |
| Local LLM | Ollama (`qwen3-vl:2b-instruct`) | Local text + multimodal vision reasoning |
| PDF Parsing & OCR | `unstructured` + Poppler + Tesseract OCR | PDF-only chunking by title, HTML tables, and photo OCR |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` | Local 384-dimensional embeddings |
| Vector + Keyword DB | Pinecone + `BM25Retriever` (`EnsembleRetriever`) | 70/30 hybrid search + local multimodal payload store |
| Reranking | Multi-Query + Reciprocal Rank Fusion (`k=60`) | Higher-accuracy retrieval when selected by user |
| Web Search | Tavily | Live web fallback when private KB lacks sufficient evidence |
| Backend & Audit | FastAPI + SQLite | REST API (`/api/chat`, `/api/chat/resume`, `/api/ingest`) |
| Frontend | React + TypeScript (Vite) | Chat UI, inline interrupt prompt, PDF upload, trace panel |

---

## Project Structure

```text
AgenticRag/
├── app/
│   ├── api/routes.py          # Chat, interrupt resume, health, and PDF-only ingest APIs
│   ├── core/config.py         # Environment settings
│   ├── core/logging.py        # Logging setup
│   ├── rag/llm_factory.py     # Groq API & Ollama qwen3-vl:2b-instruct switcher
│   ├── rag/state.py           # LangGraph state & Pydantic structured outputs
│   ├── rag/vectorstore.py     # Pinecone + BM25 Hybrid Retriever + RRF
│   ├── rag/workflow.py        # LangGraph workflow with KB probe & interrupt
│   ├── services/audit.py      # SQLite audit log
│   ├── services/ingestion.py  # PDF-only Unstructured + Tesseract OCR pipeline
│   └── main.py                # FastAPI entrypoint (serves API + built React dist)
├── frontend/                  # Vite + React + TypeScript UI
├── data/sample_kb/            # Sample knowledge base documents
├── tests/                     # Automated pytest suite
├── Dockerfile                 # Multi-stage React build + Python + OCR dependencies
├── ingest_sample_kb.py        # Optional sample KB loader
├── requirements.txt
└── run.py                     # Starts Uvicorn on http://127.0.0.1:8080
```

---

## Setup & Running

### 1. Clone & Install Dependencies
```bash
git clone https://github.com/varanasirohit2006/AgenticRag.git
cd AgenticRag
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

- Install **Poppler** and **Tesseract OCR** (used for PDF photo OCR in both API and Local modes):
  - Windows: `winget install oschwartz10612.Poppler` and `winget install UB-Mannheim.TesseractOCR`
  - Linux: `apt-get install poppler-utils tesseract-ocr libmagic1`
- For **Local mode**, install Ollama and pull the model:
  ```bash
  ollama pull qwen3-vl:2b-instruct
  ```

### 2. Configure `.env`
Copy `.env.example` to `.env` and fill in your API keys:

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.1-8b-instant
OPENROUTER_API_KEY=your_openrouter_api_key_here
OPENROUTER_MODEL=openrouter/free
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3-vl:2b-instruct
TAVILY_API_KEY=your_tavily_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_INDEX_NAME=multimodal-agentic-rag-kb
PINECONE_NAMESPACE=company-it-kb
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
ADMIN_API_KEY=change-me-in-production
```

### 3. Run Locally
1. Start the FastAPI backend (`http://127.0.0.1:8080`):
   ```bash
   python run.py
   ```
2. Start the React + TypeScript frontend (`http://localhost:5173`, proxying `/api` to `8080`):
   ```bash
   cd frontend
   npm install
   npm run dev
   ```
   Or build once (`cd frontend && npm run build`) and open `http://127.0.0.1:8080` directly.

### 4. Run Tests or Docker
```bash
# Automated backend unit & integration tests
python -m pytest -v tests/test_rag_pipeline.py

# Production container (builds React UI + Python + Poppler + Tesseract)
docker build -t omnidoc-agentic-rag .
docker run -p 8080:8080 --env-file .env omnidoc-agentic-rag
```

---

## Evaluation & Benchmark Results

Evaluated on **6 high-difficulty stress-test questions** from a 14-page networking research case study (`23CSE302_Case_Study_Report_Final.pdf`) covering multi-hop cross-page synthesis, dense comparison tables, diagram reasoning, and false-premise hallucination traps — running locally on CPU with **Ollama (`qwen3-vl:2b-instruct`)** and **HuggingFace `all-MiniLM-L6-v2`**.

### Summary Scores (`Hybrid + RRF Reranking`)
- **Faithfulness**: `90%`
- **Hallucination Rate**: `10%` *(lower is better)*
- **Answer Relevance**: `84%` *(improved from `83%` on baseline Hybrid Search)*
- **Context Precision**: `85%`
- **Context Recall**: `90%`

### Search Mode Comparison (`Local Ollama`)

| Search Mode | Faithfulness | Hallucination Rate | Answer Relevance | Context Precision | Context Recall | Avg Latency (CPU) |
|---|---|---|---|---|---|---|
| **Hybrid Search (Fast)** | 90% | 10% | 83% | 85% | 90% | 113,600 ms |
| **Hybrid + RRF Reranking** | 90% | 10% | **84%** | 85% | 90% | 65,737 ms |

### Agentic Routing Highlights (from SQLite Audit Log)
- **Total Audited Queries**: `8` (`Private KB`: `4`, `Web Search`: `2`, `Direct Chat`: `2`)
- **Adaptive Fallback**: Out-of-scope or unsupported hardware benchmark questions automatically triggered Tavily web fallback instead of fabricating answers from unrelated PDF chunks.

---

## API Endpoints

- `GET /api/health` — Service health and active Groq / OpenRouter / Ollama models
- `POST /api/chat` — Runs routing + KB probe; returns either a completed answer or an `interrupted` search-mode prompt with `thread_id`
- `POST /api/chat/resume` — Resumes an interrupted turn with `hybrid` or `hybrid_rrf`
- `POST /api/ingest` — Admin-protected (`X-Admin-Key`) `.pdf` upload with Tesseract OCR + Pinecone/BM25 indexing
- `GET /api/metrics` — Live SQLite routing summary, evaluation dataset, and saved RAG metrics
- `POST /api/metrics/dataset` — Save custom Q&A evaluation cases
- `POST /api/evaluate` — Run evaluation across `hybrid`, `hybrid_rrf`, or `both`
