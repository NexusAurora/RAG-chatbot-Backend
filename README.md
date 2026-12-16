<div align="center">

# 🧠 Company Knowledge Assistant · Backend

### A helpful answer starts with the right evidence.

<p>The backend turns a team's documents into searchable knowledge, then serves cited, document-grounded answers to the frontend.</p>

<img src="docs/images/backend-architecture.svg" alt="Architecture diagram showing the frontend, API, background worker, storage services, and Cohere working together" width="900" />

<br />

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-async-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-16-4169E1?logo=postgresql&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-vector_search-DC244C)
![Redis](https://img.shields.io/badge/Redis-queues_%26_cache-DC382D?logo=redis&logoColor=white)
![Cohere](https://img.shields.io/badge/Cohere-embeddings_%26_chat-39594D)

</div>

---

## 🌟 What does the backend do?

Think of the backend as the engine room behind the chat screen. It accepts documents and questions from the frontend, prepares documents for search, finds relevant passages, and asks the AI model to answer using those passages. It also returns citations, so people can inspect where an answer came from.

## ✨ What makes this project useful?

- **Answers tied to company documents:** the system retrieves relevant excerpts and instructs the assistant to answer from those excerpts.
- **Sources included:** answers can include document names, matching passages, and relevance scores for the frontend to show.
- **Background document processing:** uploads return quickly while a worker extracts, chunks, embeds, and indexes the file.
- **Progress you can follow:** document records report queued, processing, ready, failed, or deleting states.
- **Long conversations supported:** when chat history grows beyond the configured context budget, older turns can be summarized.
- **Faster repeat questions:** Redis caches answers by question, conversation, behavior preferences, and indexed corpus revision.
- **Configurable behavior:** context size, model names, chunking, upload limits, retrieval count, and service URLs are configurable.

## 🗣️ In plain language: how a document becomes an answer

1. **Upload** — The frontend sends a supported file to the API. The backend stores the original and records its status.
2. **Prepare** — A background worker extracts text and splits it into overlapping passages, so nearby context is preserved.
3. **Index** — Cohere turns passages into vectors (numeric representations of meaning); Qdrant stores those vectors for similarity search.
4. **Ask** — The frontend sends a question. Cohere embeds it, and Qdrant finds the most relevant passages.
5. **Answer with evidence** — Cohere receives the question and retrieved passages, then the API returns an answer and citations.

## 🔗 How the frontend and backend connect

The React/Vite frontend calls the FastAPI server over HTTP. By default, the frontend uses `http://localhost:8000/api`; set `VITE_API_URL` in the frontend to change this. During local development the API allows the Vite origins `http://localhost:5173` and `http://127.0.0.1:5173`.

```text
Browser (React UI) ── HTTP / JSON / file upload ──▶ FastAPI (:8000)
       ▲                                                │
       └──────── answer, status, citations ─────────────┘
                                                        ├── PostgreSQL: document records
                                                        ├── Redis: background jobs and answer cache
                                                        ├── ARQ worker: extract, chunk, embed, index
                                                        ├── Qdrant: searchable passage vectors
                                                        └── Cohere: embeddings and grounded responses
```

The API contract is rooted at `/api`. Interactive API documentation is available at `http://localhost:8000/docs` when the server is running.

## 🧩 Main API routes

| Method and route | Purpose |
| --- | --- |
| `GET /api/health` | Check that the API is responding. |
| `POST /api/documents` | Upload a PDF, DOCX, TXT, MD, or CSV file. |
| `GET /api/documents` | List documents and their processing status. |
| `GET /api/documents/{id}` | Read one document's status. |
| `GET /api/documents/{id}/content` | Open the stored original file. |
| `DELETE /api/documents/{id}` | Queue removal of the file and its indexed passages. |
| `POST /api/chat` | Ask a question; returns answer, conversation messages, and citations. |
| `GET/PUT /api/settings/context` | Read or update the context window setting. |
| `GET/PUT /api/settings/behavior` | Read or update custom answer preferences. |

## 🧰 Backend toolkit

| Tool | What it is used for |
| --- | --- |
| **Python 3.12** | Backend language and runtime. |
| **FastAPI + Uvicorn** | Async HTTP API and local web server. |
| **Pydantic Settings** | Loads and validates configuration from environment variables and `.env`. |
| **PostgreSQL + SQLAlchemy + asyncpg** | Stores document metadata and processing state. |
| **Redis + ARQ** | Queues background jobs and stores cached chat answers and summaries. |
| **Qdrant** | Stores vector representations of document passages and retrieves similar passages. |
| **Cohere** | Creates text embeddings and generates answers and conversation summaries. |
| **pypdf + python-docx** | Extracts text from PDF and Word files; plain text readers handle TXT, MD, and CSV. |
| **Docker Compose** | Runs the API, worker, and supporting services together. |
| **uv** | Python project and dependency workflow (`uv.lock` is included). |

## ⚡ Run the complete app locally with Docker

**You will need** Docker Compose and a Cohere API key. From the repository root (the folder containing `backend/` and `frontend/`):

1. Copy `backend/.env.example` to `backend/.env`, then set `COHERE_API_KEY`.
2. Start the data services:

   ```bash
   docker compose -f backend/compose.databases.yml up -d
   ```

3. Start the API and background worker:

   ```bash
   docker compose -f backend/compose.yml up --build -d
   ```

4. In another terminal, start the frontend:

   ```bash
   cd frontend
   npm install
   npm run dev
   ```

5. Open the frontend at `http://localhost:5173`. Explore the API at `http://localhost:8000/docs`.

The Compose files share a Docker network named `chatbot-net`. To stop the services, run `docker compose -f backend/compose.yml down` and `docker compose -f backend/compose.databases.yml down` from the repository root. Persistent database and upload data are stored in Docker volumes.

### Run services without Docker

For a manual setup, first run PostgreSQL, Redis, and Qdrant, then configure the connection URLs and API key in `backend/.env`. From `backend/`, install the project with your Python environment manager (for example `uv sync`), then start the API and worker in separate terminals:

```bash
uv run uvicorn backend.main:app --reload --port 8000
```

```bash
uv run arq backend.worker.WorkerSettings
```

## ⚙️ Configuration

Copy `.env.example` to `.env`. The backend reads these environment variables (shown with their defaults):

| Variable | Default | Meaning |
| --- | --- | --- |
| `COHERE_API_KEY` | empty | Required key for Cohere embeddings and chat. |
| `DATABASE_URL` | `postgresql+asyncpg://chatbot:chatbot@localhost:5432/chatbot` | PostgreSQL connection. |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection for jobs and caches. |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant endpoint. |
| `QDRANT_COLLECTION` | `company_documents` | Vector collection name. |
| `COHERE_EMBED_MODEL` | `embed-english-v3.0` | Cohere embedding model. |
| `COHERE_CHAT_MODEL` | `command-a-03-2025` | Cohere chat model. |
| `UPLOAD_DIR` | `./data/uploads` | Location for original uploaded files. |
| `MAX_UPLOAD_MB` | `25` | Maximum upload size. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `900` / `150` | Passage size and overlap used during indexing. |
| `TOP_K` | `6` | Maximum relevant passages retrieved for a question. |
| `CACHE_SIZE` | `100` | Maximum recent answer-cache entries to retain. |
| `CONTEXT_WINDOW_TOKENS` | `100000` | Default chat context budget. |

## 🗂️ Project map

```text
backend/
├── docs/images/                # README architecture illustration
├── src/backend/
│   ├── main.py                 # FastAPI app and HTTP routes
│   ├── worker.py               # Document ingestion and deletion jobs
│   ├── services.py             # Embeddings, retrieval, chat, and caching
│   ├── models.py               # PostgreSQL document model
│   ├── schemas.py              # API request/response models
│   ├── database.py             # Async database setup
│   └── config.py               # Environment settings and persisted UI settings
├── compose.yml                 # API and worker containers
├── compose.databases.yml       # PostgreSQL, Redis, and Qdrant containers
├── Dockerfile
├── pyproject.toml
└── uv.lock
```

## 🔐 A practical note

This project currently has no user authentication or per-company tenant isolation. Keep it on a trusted local network until those controls are added. Scanned PDFs may not contain extractable text; OCR support would be needed to index them.

<div align="center">

**Upload knowledge. Find the useful passage. Give answers people can check.** 💜

</div>
