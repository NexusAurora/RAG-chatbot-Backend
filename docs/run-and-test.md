# Run and test the chatbot locally (Windows / PowerShell)

This project runs PostgreSQL, Redis, and Qdrant in Docker. The FastAPI API and ARQ worker also run in Docker. The Vite frontend runs in a separate terminal.

## 1. Start Docker Desktop

Open Docker Desktop and wait until its status says it is running. Keep it open while using the app.

## 2. Configure the backend environment

Open PowerShell and move to the backend folder:

```powershell
Set-Location -LiteralPath 'E:\Programming\Projects__AIML\ML & Deep Learning\LLM learning\ChatBot\backend'
```

Create the local environment file once, then add your Cohere API key:

```powershell
Copy-Item .env.example .env
notepad .env
```

Set `COHERE_API_KEY` to your key and save `.env`. Do not paste the key into chat or commit `.env`.

## 3. Start PostgreSQL, Redis, and Qdrant

Run these commands from the backend folder:

```powershell
docker compose -f compose.databases.yml up -d
docker compose -f compose.databases.yml ps
```

The services are available locally at:

- PostgreSQL: `localhost:5432`
- Redis: `localhost:6379`
- Qdrant API/dashboard: `http://localhost:6333/dashboard`

Optional readiness checks:

```powershell
docker compose -f compose.databases.yml exec postgres pg_isready -U chatbot -d chatbot
docker compose -f compose.databases.yml exec redis redis-cli ping
```

Expected results include `accepting connections` and `PONG`.

## 4. Start the API and background worker

Still in the backend folder:

```powershell
docker compose -f compose.yml up --build -d
docker compose -f compose.yml ps
```

This starts two containers:

- `api` - FastAPI routes, document uploads, chat, and settings
- `worker` - ARQ background jobs for document indexing and deletion

Check the API:

```powershell
Invoke-RestMethod http://localhost:8000/api/health
```

Expected response: `status: ok`.

Open interactive API documentation at `http://localhost:8000/docs`.

## 5. Start the frontend

Open a second PowerShell window. The frontend directory is a sibling of `backend`:

```powershell
Set-Location -LiteralPath 'E:\Programming\Projects__AIML\ML & Deep Learning\LLM learning\ChatBot\frontend'
npm ci
node .\node_modules\vite\bin\vite.js --host 127.0.0.1
```

Vite prints a local address; open `http://localhost:5173` in your browser. Keep this terminal open while using the UI. Calling Vite's JavaScript entry point directly avoids `npm run` command parsing problems caused by the `&` in this workspace path.

## 6. Test the full flow in the UI

1. Open `http://localhost:5173`.
2. Upload a text-based PDF, DOCX, TXT, MD, or CSV file with **Add documents**.
3. Wait for its status to change to **Ready**. The API accepts the upload, then the ARQ worker extracts text, calls Cohere embeddings, and stores vectors in Qdrant.
4. Ask a question answered by that document. Check that the answer shows source citations.
5. In **Customize AI behavior**, enter a preference such as `Answer in short bullet points`, click **Save preferences**, then ask another question.
6. For a compaction demo, temporarily lower the **Context window** slider to `10`, save it, then send a few questions and answers. Older turns should collapse into a **Conversation Summary** entry followed by the recent turns. Set the limit back to your preferred value afterward.
7. To check answer caching through the UI, save the chosen behavior preference, ask a question, reload the page (the chat history is currently in browser memory), then ask the exact same question again with the same documents. The second answer should be marked `CACHED`. Changing the context, behavior preference, or indexed documents changes the cache key.

The answer cache key includes the question, conversation history, indexed document revision, and custom behavior. Summary results are cached in Redis for 24 hours. A first-time summary still makes an AI request.

## 7. Watch logs while testing

Run these from the backend folder in another PowerShell window:

```powershell
docker compose -f compose.yml logs -f api
docker compose -f compose.yml logs -f worker
docker compose -f compose.databases.yml logs -f postgres redis qdrant
```

Use `Ctrl+C` to stop following logs; this does not stop the containers.

For a quick container overview:

```powershell
docker compose -f compose.databases.yml ps
docker compose -f compose.yml ps
```

## 8. Stop the app

From the backend folder:

```powershell
docker compose -f compose.yml down
docker compose -f compose.databases.yml down
```

These commands stop and remove the containers but keep the named database and app-data volumes. Avoid adding `-v` unless you intentionally want to erase stored database, Qdrant, Redis, uploads, and context settings.

## Where data and settings live

- PostgreSQL stores document metadata in its Docker volume.
- Qdrant stores document chunks and embeddings in its Docker volume.
- Redis stores answer and summary caches in its Docker volume.
- Uploaded documents and the context-window/custom-behavior config are in the shared `app-data` volume mounted at `/app/data` for both API and worker.
- The frontend itself is served from the `frontend` folder by Vite.

## Troubleshooting

- **API cannot reach databases:** start the database compose group first, then the API/worker group. Confirm both `ps` commands show running services.
- **Upload stays queued or fails:** inspect `docker compose -f compose.yml logs -f worker`. Confirm `.env` has a working `COHERE_API_KEY` and the worker is running.
- **Cohere authentication error:** check the key in backend `.env`, then recreate the API and worker containers with `docker compose -f compose.yml up --build -d`.
- **Frontend cannot call API:** check that `http://localhost:8000/api/health` works and that Vite is using port `5173`.
- **Port already in use:** stop the older process/container using `5432`, `6379`, `6333`, `8000`, or `5173`, then start again.


