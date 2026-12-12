# Company Knowledge Assistant

Document based RAG chatbot with FastAPI, Cohere, Qdrant, PostgreSQL, Redis, and ARQ. Uploaded files live in the shared `data/uploads` volume; Postgres stores document metadata, and Qdrant stores chunk text and vectors.

## Run with Docker

1. Copy `.env.example` to `.env` and set `COHERE_API_KEY`.
2. Start the databases: `docker compose -f compose.databases.yml up -d`
3. Start the API and worker: `docker compose -f compose.yml up --build -d`
4. Start the frontend using the steps below, then open `http://localhost:5173`. The API docs are at `http://localhost:8000/docs`.

The two Compose projects share the `chatbot-net` Docker network. Stop each group with its matching Compose command and `down`.

## Run the frontend

From `frontend/`, run `npm install` once and then `npm run dev`. The Vite UI defaults to `http://localhost:8000/api`; override it with `VITE_API_URL` if needed.

## Ingestion and API

Upload `PDF`, `DOCX`, `TXT`, `MD`, or `CSV` through `POST /api/documents`. ARQ parses text, chunks it with overlap, embeds batches using Cohere `search_document`, and upserts Qdrant points carrying the document ID and filename. The worker allows two simultaneous jobs. Progress and status are available through `GET /api/documents` and `GET /api/documents/{id}`. `GET /api/documents/{id}/content` serves the stored file; `DELETE /api/documents/{id}` queues vector and file removal.

`POST /api/chat` embeds the question with `search_query`, retrieves the top matching chunks, and asks Cohere to answer only from those excerpts. It returns chunk citations. Redis keeps a bounded LRU-like queue of recent question answers, scoped to the current indexed corpus revision.

Set `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, and `UPLOAD_DIR` to tune ingestion and retrieval. The default size limit is 25 MB. Scanned PDFs need OCR support before their text can be indexed.

This starter has no user authentication or per-company tenant isolation yet; keep it on a trusted local network until those controls are added.
