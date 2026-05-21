# Contexta AI

Contexta AI is a production-oriented document question-answering service built with FastAPI, LangGraph, Chroma, local embeddings, and OpenRouter-compatible chat models. It ingests PDF, TXT, and Markdown files, indexes them into a local vector store, and answers questions with retrieved source context, confidence scoring, latency tracking, and retry handling.

## Features

- Document ingestion for PDF, TXT, and Markdown files
- Markdown-aware chunking with fallback recursive splitting
- Local Hugging Face embeddings with Chroma persistence
- **Hybrid Search & Vectorless Structural Navigation**: Uses LLM-guided outline mapping to route queries directly to document sections (Pageindex Navigator).
- **Intent-Aware Retrieval**: Dynamic retrieval depth and query expansion for definitions, lists, comparisons, and structural queries.
- **Advanced Reranking & Context Expansion**: CrossEncoder reranking with sliding window neighbor expansion for better grounded context.
- LangGraph workflow orchestration
- Grounded answer generation with advanced sanitization (bullet deduplication, PDF artifact removal).
- SQLite query tracking for latency, confidence, retries, and prompt version
- Minimal built-in web console at `/`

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
app/
  api/            FastAPI routes for upload and query
  core/           Settings and logging
  models/         Pydantic request and response schemas
  services/       Ingestion, retrieval, vector store, LLM, tracking
  ui/             Built-in browser console
  workflow/       LangGraph query workflow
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

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Download or place the required local models before starting the app. For example, the reranker path should match `RERANKER_MODEL_PATH` in `.env`.

## Run

```powershell
uvicorn app.main:app --reload
```

Open:

- Web console: `http://localhost:8000`
- Health check: `http://localhost:8000/health`
- API docs: `http://localhost:8000/docs`

## Docker

The Docker setup mounts runtime data and local model directories from the host:

```powershell
docker compose up --build
```

Default mounted paths:

- `./data` -> `/app/data`
- `./hf_models` -> `/app/hf_models`
- `./models` -> `/models`

## Roadmap

- Full-featured React frontend for richer document management, querying, and source inspection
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

## Notes for GitHub

Do not commit `.env`, local model directories, vector databases, uploaded documents, logs, or virtual environments. The repository is intended to contain application source, configuration examples, Docker files, and documentation only.
