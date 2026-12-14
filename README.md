# Contexta AI

Contexta AI is a document question-answering app for PDF, TXT, and Markdown. Upload two revisions of a document, ask what changed, and open the passages that support each answer. The React console also supports single-document questions, file management, and query metrics.

## Windows quickstart

From the repository root in PowerShell, use Python 3.10 x64 (verified with 3.10.11). The checkout includes the built React console.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -c requirements-windows.txt
.\.venv\Scripts\python.exe -c "import sqlite3; sqlite3.connect(':memory:').execute('CREATE VIRTUAL TABLE probe USING fts5(text)'); print('FTS5 OK')"
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

For live answers, set `OPENROUTER_API_KEY` and `SSL_VERIFY=true` in `.env`. For another OpenAI-compatible provider, use its key in that same field and set `LLM_BASE_URL` and `LLM_MODEL` to that provider's endpoint and model ID. [NVIDIA benchmark configuration](benchmarks/README.md#frozen-nvidia-replay)

The embedding model (`BAAI/bge-small-en-v1.5`) and reranker (`cross-encoder/ms-marco-MiniLM-L6-v2`) run locally. The first upload and comparison may download their weights from Hugging Face. To download or verify them before starting the server, run:

```powershell
.\.venv\Scripts\python.exe -c "from app.services.vector_store import get_embeddings; from app.services.retrieval import get_reranker; get_embeddings(); get_reranker(); print('Local models ready')"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [the console](http://127.0.0.1:8000) or [the API docs](http://127.0.0.1:8000/docs). In a second PowerShell window, `Invoke-RestMethod http://127.0.0.1:8000/health` should report `status: ok`. Press **Ctrl+C** in the server window when finished.

If you change the frontend, rebuild the files served by FastAPI. This step was verified with Node.js 24.13.0 and npm 11.6.2.

```powershell
Push-Location frontend
npm.cmd ci
npm.cmd run build
Pop-Location
```

## Model connections

Open **Model Connections** in the normal app. Choose a provider, enter its chat model ID and API key, and select **Test connection** to send a short test message. **Save and use** activates the connection for new questions, comparisons, and summaries. Switch between saved models or select **Server default** to use the existing `.env` configuration.

Presets cover OpenAI, OpenRouter, NVIDIA, Groq, Google Gemini, and local Ollama. For Ollama, start its server and use an installed model ID. Use **Custom OpenAI-compatible** for other Chat Completions servers and enter the base URL before `/chat/completions`. Custom URLs accept HTTPS and local HTTP. [OpenAI](https://developers.openai.com/api/reference/resources/chat) · [OpenRouter](https://openrouter.ai/developers) · [NVIDIA](https://docs.nvidia.com/aiq-blueprint/2.0.0/customization/swapping-models.html) · [Groq](https://console.groq.com/docs/openai) · [Gemini](https://ai.google.dev/gemini-api/docs/openai) · [Ollama](https://docs.ollama.com/api/openai-compatibility)

The settings panel is available from the local browser. Connections and API keys are stored in the local `model-connections.sqlite3` file beside the tracking database. Keys are stored in plain text, so keep that file private. The provider receives the question and relevant source excerpts when the app generates a reply. Revision comparisons use Chat Completions JSON mode. The benchmark runner continues to use its documented model settings.

## Two-minute demo

To run the demo without a provider key, launch the following command in place of the Uvicorn command above. It uses the same console, local retrieval, and source previews, with simulated generation for the two demo questions and a fresh index under `data/`.

```powershell
.\.venv\Scripts\python.exe -m docs.demo.serve
```

1. Download [Inspection manual v1](docs/demo/Inspection%20manual%20v1.txt) and [Inspection manual v2](docs/demo/Inspection%20manual%20v2.txt). In **Data Management**, upload v1. Open its file details and use **Upload New Revision** to upload v2 into the same document.
2. In **Chat Assistant**, choose **Compare revisions** and select v1 and v2 in order. Ask `Compare the inspection deadline.` The expected result is a change from **30 days** to **20 days**. Open both citations in turn to check the highlighted sentence on page 1 of each revision.
3. With the same pair selected, ask `Compare the inspection deadline and extension requirement.` The deadlines still have supporting passages. The extension requirement is unverified because neither revision specifies one. The expected result is **Partial comparison**.

The screenshots use simulated model responses. Live answers can vary with the hosted model.

![Desktop comparison showing 30 days versus 20 days with the v1 source open](docs/images/desktop-comparison.png)

- [Mobile partial comparison](docs/images/mobile-partial-comparison.png)
- [Mobile source reader highlighting the v2 deadline](docs/images/mobile-source-reader.png)

## Linux and macOS setup

The native setup was verified on Windows x64 with Python 3.10.11. On Linux or macOS, use Python 3.10 with a build of SQLite that includes FTS5. This setup has no platform-specific dependency lock, and package availability depends on your CPU architecture.

```sh
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c "import sqlite3; sqlite3.connect(':memory:').execute('CREATE VIRTUAL TABLE probe USING fts5(text)')"
test -f .env || cp .env.example .env
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open the [console](http://127.0.0.1:8000). For live answers, select a provider in **Model Connections** or set the server-default credentials in `.env` and restart. For the simulated demo, stop Uvicorn and run `.venv/bin/python -m docs.demo.serve`.

## Docker

Docker Compose builds the React console with Node.js 24 and serves it from the Python 3.10 container. No host Python or Node installation is needed.

From the repository root, create `.env` if it does not already exist. Set `OPENROUTER_API_KEY` for the server-default provider before starting. Review older `.env` files and set `SSL_VERIFY=true` if they contain the previous default.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
docker compose up --build -d
docker compose logs -f app
```

On Linux or macOS, use `test -f .env || cp .env.example .env` for the first line. Check [health](http://127.0.0.1:8000/health) and open the [console](http://127.0.0.1:8000). Stop the service with `docker compose down`.

| Host directory | Container path | Contents |
| --- | --- | --- |
| `./data` | `/app/data` | Uploads, vector and keyword indexes, and SQLite databases |
| `./hf_models` | `/app/hf_models` | Hugging Face model cache |
| `./models` | `/models` | Optional predownloaded reranker, mounted read-only |

Compose publishes port 8000 on host loopback. The app is intended for local use and its document, query, and log endpoints lack authentication. If you need remote access, put the app behind an authenticated gateway. Use the server-default provider via `.env` in Compose if Docker networking prevents requests from passing the Model Connections loopback check.

## Configuration

Copy [`.env.example`](.env.example) to `.env` and restart the app after editing it. Saved model connections override the server-default provider when active.

| Setting | Default | Purpose |
| --- | --- | --- |
| `OPENROUTER_API_KEY` | Empty | Credential for the server-default provider, including another compatible endpoint |
| `LLM_BASE_URL`, `LLM_MODEL` | OpenRouter API, `openrouter/auto` | Chat Completions base URL and default model ID |
| `MAX_TOKENS` | `2048` | Maximum provider output tokens |
| `MODEL_CONNECTIONS_ENABLED` | `true` | Enable local model profiles. The demo disables them |
| `SSL_VERIFY`, `SSL_CA_BUNDLE` | `true`, empty | Verify provider certificates and optionally supply a custom CA bundle. Saved model connections always verify HTTPS certificates |
| `EMBEDDING_MODEL`, `RERANKER_MODEL_PATH` | `BAAI/bge-small-en-v1.5`, `/models/ms-marco-MiniLM-L6-v2` | Local retrieval models. When the default reranker path is missing, it uses the Hugging Face model ID |
| `VECTOR_DB_DIR`, `UPLOAD_DIR`, `TRACKING_DB_PATH` | `./data/chroma`, `./data/uploads`, `./data/tracking.db` | Persistent storage paths. Compose sets container equivalents |
| `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K` | `4000`, `600`, `25` | Passage sizing and default retrieval shortlist |
| `MAX_RETRIES`, `MIN_CONFIDENCE` | `1`, `0.45` | Query retry limit and confidence threshold |

Use `SSL_CA_BUNDLE` if your provider or proxy uses a private CA. The bundle path must be readable from the process, including inside the container if you use Docker.

## Architecture

```mermaid
flowchart TD
    UI["React console"] --> API["FastAPI"]
    API -->|Upload| Ingest["Parse pages, chunk text, assign revision and passage IDs"]
    Ingest --> Files[("Original files and extracted pages")]
    Ingest --> Embeddings["Local embeddings"]
    Embeddings --> Dense[("Chroma vectors")]
    Ingest --> Lexical[("SQLite FTS5 / BM25")]

    API -->|Question| Route{"Query routing"}
    Route -->|Standard question| Graph["LangGraph query planning and structural navigation"]
    Route -->|Comparison| Pair["Resolve two revisions"]
    Graph -->|Search fallback| Search["Hybrid search, rank fusion, and cross-encoder reranking"]
    Pair -->|Retrieve per revision| Search
    Search <--> Dense
    Search <--> Lexical
    Search -->|Standard question| Answer["Model answer generation"]
    Graph -->|Direct section match| Answer
    Search -->|Comparison| Verify["Model excerpt selection and support verification"]
    Files --> Verify
    Answer --> Result["Answer and sources"]
    Verify --> Result
    Result --> UI
    Result --> Logs[("SQLite query metrics")]
    API -->|Citation preview| Files
```

| Path | Contents |
| --- | --- |
| `app/api/`, `app/models/` | HTTP routes and request and response schemas |
| `app/services/`, `app/workflow/` | Ingestion, storage, retrieval, comparison, and LangGraph orchestration |
| `frontend/`, `app/ui/` | React source and the generated console served by FastAPI |
| `docs/demo/`, `docs/images/` | Demo launcher, sample revisions, and screenshots |
| `tests/`, `benchmarks/` | Automated regression tests and frozen evaluation inputs and results |
| `data/` | Local runtime data, ignored by Git |

## Development checks

Run the backend tests from the repository root and then lint and rebuild the console.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
Push-Location frontend
npm.cmd ci
npm.cmd run lint
npm.cmd run build
Pop-Location
```

On Linux or macOS, use `.venv/bin/python`, `cd frontend`, and `npm`. The tests use temporary storage and mocked model calls. The frontend build regenerates `app/ui/`. Include updated generated assets when committing frontend changes so the native quickstart serves the matching console.

## Frozen benchmark

The 100-question benchmark uses 14 pinned documents across seven families. Development and held-out questions come from different families. One reviewer scored complete answers and checked comparison citations. Comparison questions supplied the reference revision IDs.

| Metric | Development | Held-out |
|---|---:|---:|
| Correct answers | 32/32 | 53/68 |
| Correct comparisons | 9/9 | 10/16 |
| Correct abstentions | 4/4 | 7/9 |
| Warm latency, median / p95 | 21.1 s / 53.3 s | 27.7 s / 58.4 s |

Validate the corpus and its document hashes without a provider credential:

```powershell
.\.venv\Scripts\python.exe -m benchmarks.run --manifest benchmarks/public/reference-v1.json --validate
```

Follow the [benchmark replay instructions](benchmarks/README.md#frozen-nvidia-replay) to build separate indexes and run the development and held-out questions. The [benchmark report](benchmarks/README.md#frozen-evaluation-results) includes the original environment, per-category results, latency trade-offs, and known failure cases. The application includes comparison and generation recovery changes made after the frozen evaluation.

## Document revisions and source previews

Uploading a file with the same filename groups it with earlier revisions by default. Use **Upload New Revision** in the file details to group a differently named upload with that document. API callers can send the selected record's `document_id` as an optional multipart field to `POST /upload`. Identical bytes within a document reuse the indexed revision.

New query sources include a `passage_id`, `revision_id`, page number, and character offsets. The citation viewer uses `GET /api/files/preview?passage_id=...` to open the extracted page at that passage. Offsets are zero-based Unicode character positions within the returned page text. PDF page numbers are one-based. Text and Markdown files use page 1. Existing sources can still use `stored_path` for a whole-document preview.

To backfill page locations and revision metadata, build a fresh generation from the currently indexed originals:

```powershell
.\.venv\Scripts\python.exe -m app.services.reindex --output data/generations/page-markdown-v1
```

Choose a new output directory. The command records source files, individual errors, and passage verification in `report.json`. Keep the prior index available. After confirming `ready: true`, point both `VECTOR_DB_DIR` and `UPLOAD_DIR` at the paths in the report and restart the server. Roll back by restoring the previous pair of paths. Build the generation in the target runtime so the stored paths match that runtime. For Docker Compose, build it inside the container and set the two paths under the service's `environment` section before restarting.

## Indexed hybrid search

Contexta combines Chroma vector search and SQLite FTS5 BM25 with reciprocal rank fusion. The cross-encoder reranks the combined shortlist before the workflow adds neighboring passages. The derived keyword index lives at `VECTOR_DB_DIR/lexical.sqlite3`. Contexta backfills it from Chroma on first use and keeps it current on upload and deletion. After an interrupted update, the next access rebuilds it from Chroma. The Python SQLite runtime must include FTS5.

`POST /query` accepts optional `document_id` and `revision_id` fields. Both search branches apply these filters before limiting candidates. With both fields present, a passage must match both. An omitted filter searches all indexed documents and revisions.

## Compare two revisions

Name two indexed file revisions in chat, such as “Compare the reporting deadline in relay-v1.md and relay-v2.md.” For same-name revisions, API callers can pass two IDs from `GET /api/files` as `compare_revision_ids` in the query request. Pass a `document_id` as well to limit revision selection to that document.

The optional `comparison` response gives each side its revision ID and verified verbatim quotations with page and passage IDs. The model selects numbered sentences or table rows, and Contexta reads their exact text. A separate model call checks whether each quotation answers the question in context. When it can verify one comparable value on each side, the response also contains a `finding` with the values, both supporting passage IDs, and whether they changed. Values come directly from the quotations.

Click a retrieved source to open its passage. When evidence is missing, the app can retry that side once, subject to the existing retry setting. It names any side that remains unverified and keeps the other side’s evidence. Ambiguous names or unavailable IDs return `clarification_required`. Query logs record comparison timings, ranked passage IDs, retry counts, and token usage where available.

## API

The running server provides [interactive API docs](http://127.0.0.1:8000/docs) and an [OpenAPI schema](http://127.0.0.1:8000/openapi.json).

### Upload a document

```http
POST /upload
Content-Type: multipart/form-data
```

- `file`: PDF, TXT, or Markdown document
- `document_id`: Optional ID from `GET /api/files` to attach the upload as a revision of an existing document

The response includes `status`, `filename`, and `chunks_indexed`. Use `GET /api/files` after uploading to get the document and revision IDs.

### Query documents

```http
POST /query
Content-Type: application/json
```

```json
{
  "query": "What are the refund terms?"
}
```

A standard query can include `document_id`, `revision_id`, or both to scope retrieval. It returns the answer, confidence, retrieved source context, retry count, latency in milliseconds, and prompt version. For standard answers, `generation_status` is `ok` when generation succeeds or `generation_failed` when the provider fails to produce a usable answer after recovery. A successful answer can still report that the sources lack evidence. A generation failure can still return retrieved passages.

### Request a revision comparison

Send an ordered pair of revision IDs from `GET /api/files`. Replace the example IDs with the IDs from your index. You can include `document_id` to scope the pair. Sending both `compare_revision_ids` and a single `revision_id` returns HTTP 422.

```json
{
  "query": "Compare the inspection deadline and extension requirement.",
  "document_id": "inspection-manual-doc-id",
  "compare_revision_ids": ["manual-v1-id", "manual-v2-id"]
}
```

This example shows the partial result when the deadlines have verified citations and the extension requirement has no supporting passage. The response uses illustrative IDs, and `source_context` is shortened to one entry.

```json
{
  "answer": "Revision 1 requires 30 days. Revision 2 requires 20 days. The extension requirement is unverified.",
  "confidence": 0.0,
  "source_context": [
    {
      "content": "Return the inspection form within 30 days.",
      "source": "Inspection manual v1.txt",
      "metadata": {
        "document_id": "inspection-manual-doc-id",
        "revision_id": "manual-v1-id",
        "passage_id": "manual-v1-passage-id",
        "page": 1,
        "start_offset": 0,
        "end_offset": 42
      }
    }
  ],
  "retries_used": 1,
  "latency_ms": 1200,
  "prompt_version": "revision-comparison-v12",
  "generation_status": null,
  "comparison": {
    "status": "partial",
    "sides": [
      {
        "revision_id": "manual-v1-id",
        "source": "Inspection manual v1.txt",
        "claims": [
          {
            "passage_id": "manual-v1-passage-id",
            "page": 1,
            "quote": "Return the inspection form within 30 days."
          }
        ],
        "missing_facts": ["Extension requirement"]
      },
      {
        "revision_id": "manual-v2-id",
        "source": "Inspection manual v2.txt",
        "claims": [
          {
            "passage_id": "manual-v2-passage-id",
            "page": 1,
            "quote": "Return the inspection form within 20 days."
          }
        ],
        "missing_facts": ["Extension requirement"]
      }
    ],
    "choices": [],
    "finding": null,
    "verification_error": null
  }
}
```

For comparisons, read `comparison.status` because `generation_status` is `null`. The status can be `complete`, `partial`, `insufficient_evidence`, or `clarification_required`. Use `choices` to resolve an ambiguous pair. A completed single-value comparison can include a `finding` with `kind`, `values`, and `passage_ids` in the requested order. Verification that reached the model’s output limit can return `verification_error: "output_limit"` alongside any verified evidence.

Use `GET /api/files/preview?passage_id=manual-v1-passage-id` to get the full extracted page, passage metadata, and highlight text. The character offsets locate the indexed passage, and `claims[].quote` identifies the verified quotation within it.

## Roadmap

- Server-side conversation history and multi-turn retrieval context
- RAGAS-based evaluation for automated retrieval and answer quality assessment
