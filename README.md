# OmniDoc Agentic RAG

A full-stack **Multimodal Agentic RAG application** built with **LangGraph, FastAPI, React + TypeScript, Pinecone, BM25 Hybrid Search, Reciprocal Rank Fusion (RRF), Unstructured + Tesseract OCR, Groq, Ollama (`qwen3-vl:2b-instruct`), and Tavily**.

---

## 1. Architecture & Workflow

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

## 2. Main Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| Agent workflow | LangGraph (`MemorySaver` + `interrupt`) | Routing, KB probe, human search-mode choice, web fallback |
| Cloud LLM | Groq (`openai/gpt-oss-20b`) | Fast API routing, grading, query variations, and generation |
| Local LLM | Ollama (`qwen3-vl:2b-instruct`) | Local text + multimodal vision reasoning |
| PDF Parsing & OCR | `unstructured` + Poppler + Tesseract OCR | PDF-only chunking by title, HTML tables, and photo OCR |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` | Local 384-dimensional embeddings |
| Vector + Keyword DB | Pinecone + `BM25Retriever` (`EnsembleRetriever`) | 70/30 hybrid search + local multimodal payload store |
| Reranking | Multi-Query + Reciprocal Rank Fusion (`k=60`) | Higher-accuracy retrieval when selected by user |
| Web Search | Tavily | Live web fallback when private KB lacks sufficient evidence |
| API & Audit | FastAPI + SQLite | REST endpoints (`/api/chat`, `/api/chat/resume`, `/api/ingest`) |
| Frontend | React + TypeScript (Vite) | Chat UI, inline search-mode interrupt prompt, PDF upload, trace panel |

---

## 3. Project Structure

```text
OmniDoc-Agentic-RAG/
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
├── data/sample_kb/            # Sample IT policies
├── tests/                     # Automated pytest suite
├── Dockerfile                 # Multi-stage React build + Python + OCR dependencies
├── ingest_sample_kb.py        # Sample KB loader
├── requirements.txt
└── run.py                     # Starts Uvicorn on http://127.0.0.1:8080
```

---

## 4. Setup & Running

### 1. Install Python & System Dependencies
- Install Python packages:
  ```bash
  pip install -r requirements.txt
  ```
- Ensure **Poppler** and **Tesseract OCR** are installed (used for PDF photo OCR in both API and Local modes):
  - Windows: `winget install oschwartz10612.Poppler` and `winget install UB-Mannheim.TesseractOCR`
  - Linux: `apt-get install poppler-utils tesseract-ocr libmagic-dev`
- For **Local mode**, install Ollama and pull the model:
  ```bash
  ollama pull qwen3-vl:2b-instruct
  ```

### 2. Configure `.env`
Copy `.env.example` to `.env` and fill in your keys:

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-20b
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen3-vl:2b-instruct
TAVILY_API_KEY=your_tavily_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_INDEX_NAME=multimodal-agentic-rag-kb
PINECONE_NAMESPACE=company-it-kb
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
ADMIN_API_KEY=change-me-in-production
```

### 3. (Optional) Load Sample Knowledge Base
```bash
python ingest_sample_kb.py
```

### 4. Run Backend & React Frontend
Terminal 1 (FastAPI backend on port `8080`):
```bash
python run.py
```

Terminal 2 (React + TypeScript dev server on port `5173`, proxying `/api` to `8080`):
```bash
cd frontend
npm install
npm run dev
```

Or build the frontend (`cd frontend && npm run build`) and access everything directly at `http://127.0.0.1:8080`.
