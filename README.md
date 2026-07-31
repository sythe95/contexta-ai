# Contexta AI

Contexta AI is a production-oriented document question-answering service built with FastAPI, LangGraph, Chroma, local embeddings, and OpenRouter-compatible chat models. It ingests PDF, TXT, and Markdown files, indexes them into a local vector store, and answers questions with retrieved source context, confidence scoring, latency tracking, and retry handling.

## Features

- **Contexta AI Web Console**: React + TypeScript single-page dashboard featuring real-time file upload indicators, database stats, document list previews, instant pre-cached document summaries, and interactive Chat Assistant.
- Document ingestion for PDF, TXT, and Markdown files
- Markdown-aware chunking with fallback recursive splitting
- Local Hugging Face embeddings with Chroma persistence
- **Hybrid Search & Vectorless Structural Navigation**: Uses LLM-guided outline mapping to route queries directly to document sections (Pageindex Navigator).
- **Intent-Aware Retrieval**: Dynamic retrieval depth and query expansion for definitions, lists, comparisons, and structural queries.
- **Advanced Reranking & Context Expansion**: CrossEncoder reranking with sliding window neighbor expansion for better grounded context.
- LangGraph workflow orchestration
- Grounded answer generation with advanced sanitization (bullet deduplication, PDF artifact removal).
- SQLite query tracking for latency, confidence, retries, and prompt version

## User Interface Showcase

### 1. Multi-Document Chat Assistant & Source Preview
Ask questions across all your indexed knowledge bases without needing to manually select a specific document. Clicking any citation badge opens the interactive **Source Preview Slide-Out Panel**, rendering the exact raw text snippet, header, and page metadata.

![Chat Assistant & Source Preview](docs/images/chat_assistant_source_preview.png)

### 2. Knowledge Base Management & Instant AI Summaries
Inspect indexed documents, status badges, chunk breakdowns, and file sizes. Selecting any document instantly generates a pre-cached executive summary using the LLM.

![Data Management & AI Summaries](docs/images/data_management_ai_summary.png)

### 3. Analytics & System Dashboard
Monitor system health, total indexed files, chunk metrics, query volume, and average latency metrics in real time.

![Analytics & Dashboard Overview](docs/images/dashboard_overview.png)

## Architecture

```mermaid
flowchart TD
    UI[Web Console] --> API[FastAPI API]
    API --> Upload[/POST /upload/]
    API --> Query[/POST /query/]

    Upload --> Loader[Document Loader]
    Loader --> Splitter[Header + Recursive Splitters]
    Splitter --> Embedder[Local Hugging Face Embeddings]
    Embedder --> Chroma[(Chroma Vector Store)]
    Upload --> Files[(Uploaded Documents)]

    Query --> Graph[LangGraph Workflow]
    Graph --> Rewrite[Query Rewrite + Intent Classification]
    Rewrite --> Navigate{Pageindex Navigator}
    
    Navigate -- "Structure Match" --> Rerank[CrossEncoder Reranker]
    Navigate -- "No Direct Match" --> Retrieve[Semantic Hybrid Retrieval]
    
    Retrieve --> Rerank
    Rerank --> Expand[Sliding Window Neighbor Expansion]
    Expand --> Generate[Grounded LLM Generation]
    Generate --> Sanitize[Answer Sanitization]
    Sanitize --> Evaluate[Confidence Evaluation]
    Evaluate --> Retry{Retry Needed?}
    
    Retry -- yes --> Generate
    Retry -- no --> Response[Answer + Sources]
    
    Response --> Tracker[(SQLite Tracking DB)]
    Response --> UI
```

## Project Structure

```text
├── app/                  # FastAPI Backend Application
│   ├── api/              # API routes (upload, query, stats, logs)
│   ├── core/             # Configuration and logging setup
│   ├── models/           # Pydantic schemas
│   ├── services/         # Ingestion, Chroma vector database, LLM, tracking services
│   ├── ui/               # Built static files of the compiled React frontend
│   └── workflow/         # LangGraph workflow orchestration graph
├── frontend/             # React + TypeScript Web Console (Vite build system)
│   ├── src/              # React views, components, and styles
│   └── vite.config.ts    # Frontend builder configuration
├── data/                 # Local data persistence (uploads, Chroma DB, tracking DB)
└── models/               # Local embeddings and reranker models
```

## Requirements

- Python 3.10+
- Local embedding model cache for `BAAI/bge-small-en-v1.5`
- Local CrossEncoder reranker model, commonly `ms-marco-MiniLM-L6-v2`
- OpenRouter API key or another OpenAI-compatible provider configured through `LLM_BASE_URL`

## Configuration

Create a local `.env` from the example:

```powershell
Copy-Item .env.example .env
```

Required setting:

- `OPENROUTER_API_KEY`

Important optional settings:

- `LLM_MODEL`
- `LLM_BASE_URL`
- `EMBEDDING_MODEL`
- `RERANKER_MODEL_PATH`
- `VECTOR_DB_DIR`
- `UPLOAD_DIR`
- `TRACKING_DB_PATH`
- `CHUNK_SIZE`
- `CHUNK_OVERLAP`
- `TOP_K`
- `MAX_RETRIES`
- `MIN_CONFIDENCE`
- `SSL_VERIFY`
- `SSL_CA_BUNDLE`

The default app configuration expects runtime data under `./data`, embedding cache under `./hf_models`, and reranker files under `./models`. These directories are intentionally ignored by Git.

## Local Setup

### 1. Python Environment & Backend Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Download or place the required local models before starting the app. For example, the reranker path should match `RERANKER_MODEL_PATH` in `.env`.

### 2. Frontend Assets Compilation (Node.js required locally)
To compile the React user interface for FastAPI to serve:
```powershell
cd frontend
npm install
npm run build
cd ..
```
*Note: This automatically builds and deploys compiled production files directly to the `app/ui/` folder.*

## Run

To launch the backend serving both the REST API and the React Web Console:
```powershell
uvicorn app.main:app --reload
```

Open in your browser:
- Web console: `http://localhost:8000`
- Health check: `http://localhost:8000/health`
- API docs: `http://localhost:8000/docs`

## Docker

The Docker setup uses a **multi-stage build** to compile the React frontend inside a Node environment, then copy the assets into the Python production environment. You do not need Node or NPM installed locally on your host.

To build and run the services:
```powershell
docker compose up --build -d
```

Default mounted paths for database and model persistence:
- `./data` -> `/app/data`
- `./hf_models` -> `/app/hf_models`
- `./models` -> `/models`

## Roadmap

- Conversation history with persisted sessions and multi-turn context
- RAGAS-based evaluation pipeline for automated retrieval and answer quality assessment

## API

### Upload a document

```http
POST /upload
Content-Type: multipart/form-data
```

Form field:

- `file`: PDF, TXT, or Markdown document

### Query documents

```http
POST /query
Content-Type: application/json
```

Request:

```json
{
  "query": "What are the refund terms?"
}
```

Response includes:

- `answer`
- `confidence`
- `source_context`
- `retries_used`
- `latency_ms`
- `prompt_version`
