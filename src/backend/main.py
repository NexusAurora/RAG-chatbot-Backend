import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from arq import create_pool
from arq.connections import RedisSettings
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config import get_context_window_tokens, get_custom_behavior, set_context_window_tokens, set_custom_behavior, settings
from backend.database import Base, engine, get_session
from backend.models import Document
from backend.schemas import BehaviorSettings, ChatRequest, ChatResponse, ContextSettings, DocumentOut
from backend.services import answer_question, estimate_tokens, summarize_conversation


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    yield
    await engine.dispose()


app = FastAPI(title="Company Knowledge Assistant", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def queue_job(function: str, *args):
    redis = await create_pool(RedisSettings.from_dsn(settings.redis_url))
    try:
        return await redis.enqueue_job(function, *args)
    finally:
        await redis.close()


@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.get("/api/settings/context", response_model=ContextSettings)
async def read_context_settings():
    return ContextSettings(context_window_tokens=get_context_window_tokens())


@app.put("/api/settings/context", response_model=ContextSettings)
async def update_context_settings(body: ContextSettings):
    return ContextSettings(context_window_tokens=set_context_window_tokens(body.context_window_tokens))


@app.get("/api/settings/behavior", response_model=BehaviorSettings)
async def read_behavior_settings():
    return BehaviorSettings(custom_behavior=get_custom_behavior())


@app.put("/api/settings/behavior", response_model=BehaviorSettings)
async def update_behavior_settings(body: BehaviorSettings):
    return BehaviorSettings(custom_behavior=set_custom_behavior(body.custom_behavior))


@app.post("/api/documents", response_model=DocumentOut, status_code=202)
async def upload_document(file: UploadFile = File(...), session: AsyncSession = Depends(get_session)):
    filename = Path(file.filename or "upload").name
    suffix = Path(filename).suffix.lower()
    if suffix not in {".pdf", ".docx", ".txt", ".md", ".csv"}:
        raise HTTPException(415, "Supported files: PDF, DOCX, TXT, MD, CSV")
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    document_id = uuid.uuid4()
    target = upload_dir / f"{document_id}{suffix}"
    size = 0
    try:
        with target.open("wb") as out:
            while data := await file.read(1024 * 1024):
                size += len(data)
                if size > settings.max_upload_mb * 1024 * 1024:
                    raise HTTPException(413, f"File exceeds {settings.max_upload_mb} MB")
                out.write(data)
        document = Document(id=document_id, filename=filename, content_type=file.content_type or "application/octet-stream", file_path=str(target))
        session.add(document)
        await session.commit()
        await session.refresh(document)
        try:
            await queue_job("ingest_document", str(document.id))
        except Exception:
            document.status, document.error = "failed", "Background worker queue is unavailable"
            await session.commit()
        return document
    except Exception:
        target.unlink(missing_ok=True)
        raise


@app.get("/api/documents", response_model=list[DocumentOut])
async def list_documents(session: AsyncSession = Depends(get_session)):
    result = await session.scalars(select(Document).order_by(Document.created_at.desc()))
    return list(result)


@app.get("/api/documents/{document_id}")
async def get_document(document_id: uuid.UUID, session: AsyncSession = Depends(get_session)):
    document = await session.get(Document, document_id)
    if not document:
        raise HTTPException(404, "Document not found")
    return DocumentOut.model_validate(document)


@app.get("/api/documents/{document_id}/content")
async def get_document_content(document_id: uuid.UUID, session: AsyncSession = Depends(get_session)):
    document = await session.get(Document, document_id)
    if not document:
        raise HTTPException(404, "Document not found")
    path = Path(document.file_path)
    if not path.exists():
        raise HTTPException(404, "Stored file is unavailable")
    return FileResponse(path, media_type=document.content_type, content_disposition_type="inline", filename=document.filename)


@app.delete("/api/documents/{document_id}", status_code=202)
async def delete_document(document_id: uuid.UUID, session: AsyncSession = Depends(get_session)):
    document = await session.get(Document, document_id)
    if not document:
        raise HTTPException(404, "Document not found")
    previous_status = document.status
    document.status = "deleting"
    await session.commit()
    try:
        await queue_job("delete_document", str(document_id))
    except Exception as exc:
        document.status = previous_status
        await session.commit()
        raise HTTPException(503, "Could not queue document deletion") from exc
    return {"id": str(document_id), "status": "deleting"}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(body: ChatRequest, session: AsyncSession = Depends(get_session)):
    question = body.question.strip()
    if not question:
        raise HTTPException(422, "Question cannot be empty")
    count, latest = (await session.execute(select(func.count(Document.id), func.max(Document.updated_at)).where(Document.status == "ready"))).one()
    context_limit = get_context_window_tokens()
    messages = [item.model_dump() for item in body.messages]
    messages.append({"role": "user", "text": question})
    prior_summaries = [message for message in messages if message.get("is_summary")]
    history = [message for message in messages if not message.get("is_summary")]
    budget_size = sum(estimate_tokens(message["text"]) for message in messages)
    summary_text = "\n".join(message["text"] for message in prior_summaries)
    if budget_size > context_limit and len(history) > 1:
        # Keep the latest user turn and as much recent history as fits in 70% of
        # the configured window, leaving room for the summary and model output.
        keep_budget = max(1, int(context_limit * 0.7))
        kept: list[dict] = []
        used = 0
        for message in reversed(history):
            cost = estimate_tokens(message["text"])
            if kept and used + cost > keep_budget:
                break
            kept.append(message)
            used += cost
        kept.reverse()
        removed = history[:len(history) - len(kept)]
        if removed:
            summary_input = [
                {"role": "assistant", "text": item["text"]}
                for item in prior_summaries
            ] + removed
            summary_text = await summarize_conversation(summary_input)
        history = kept
    messages = ([{"role": "assistant", "text": summary_text, "is_summary": True}] if summary_text else []) + history
    if count:
        answer, citations, cached = await answer_question(
            question,
            f"{count}:{latest.isoformat() if latest else ''}",
            "",
            messages[:-1],
            get_custom_behavior(),
        )
    else:
        answer, citations, cached = "Upload a document and wait for processing before asking a question.", [], False
    messages.append({"role": "assistant", "text": answer})
    return ChatResponse(answer=answer, citations=citations, cached=cached, messages=messages)
