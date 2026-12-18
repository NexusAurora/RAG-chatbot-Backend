import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from arq import create_pool
from arq.connections import RedisSettings
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy import func, select
from sqlalchemy import inspect
from sqlalchemy.ext.asyncio import AsyncSession
from qdrant_client import models

from backend.config import get_context_window_tokens, get_custom_behavior, set_context_window_tokens, set_custom_behavior, settings
from backend.database import Base, engine, get_session
from backend.models import Chat, Document, Message
from backend.schemas import BehaviorSettings, ChatCreate, ChatOut, ChatRequest, ChatResponse, ContextSettings, DocumentOut, MessageOut
from backend.services import answer_question, embed_texts, estimate_tokens, qdrant, summarize_conversation


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with engine.begin() as connection:
        # Keep the explicit chat_id/message_id column names when upgrading a
        # database created by an earlier iteration of this feature.
        tables = await connection.run_sync(lambda sync: set(inspect(sync).get_table_names()))
        if "chats" in tables:
            columns = await connection.run_sync(lambda sync: {column["name"] for column in inspect(sync).get_columns("chats")})
            if "id" in columns and "chat_id" not in columns:
                await connection.exec_driver_sql("ALTER TABLE chats RENAME COLUMN id TO chat_id")
        if "messages" in tables:
            columns = await connection.run_sync(lambda sync: {column["name"] for column in inspect(sync).get_columns("messages")})
            if "id" in columns and "message_id" not in columns:
                await connection.exec_driver_sql("ALTER TABLE messages RENAME COLUMN id TO message_id")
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


@app.get("/api/chats", response_model=list[ChatOut])
async def list_chats(session: AsyncSession = Depends(get_session)):
    result = await session.scalars(select(Chat).order_by(Chat.timestamp.desc()))
    return list(result)


@app.post("/api/chats", response_model=ChatOut, status_code=201)
async def create_chat(body: ChatCreate, session: AsyncSession = Depends(get_session)):
    chat = Chat(name=body.name.strip() or "New chat")
    session.add(chat)
    await session.commit()
    await session.refresh(chat)
    return chat


@app.get("/api/chats/{chat_id}/messages", response_model=list[MessageOut])
async def list_chat_messages(chat_id: uuid.UUID, session: AsyncSession = Depends(get_session)):
    if not await session.get(Chat, chat_id):
        raise HTTPException(404, "Chat not found")
    result = await session.scalars(select(Message).where(Message.chat_id == chat_id).order_by(Message.order))
    return list(result)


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


@app.get("/api/vectors")
async def list_vectors(document_id: uuid.UUID | None = None, limit: int = 100, offset: str | None = None):
    """Browse stored chunks and their vectors. Embeddings are returned for inspection."""
    if not await qdrant.collection_exists(settings.qdrant_collection):
        return {"collection": settings.qdrant_collection, "points": [], "next_offset": None}
    collection = await qdrant.get_collection(settings.qdrant_collection)
    conditions = []
    if document_id:
        conditions.append(models.FieldCondition(key="document_id", match=models.MatchValue(value=str(document_id))))
    points, next_offset = await qdrant.scroll(
        collection_name=settings.qdrant_collection,
        scroll_filter=models.Filter(must=conditions) if conditions else None,
        limit=max(1, min(limit, 500)), offset=offset, with_payload=True, with_vectors=True,
    )
    return {
        "collection": settings.qdrant_collection,
        "points_count": collection.points_count,
        "vector_size": collection.config.params.vectors.size,
        "next_offset": str(next_offset) if next_offset is not None else None,
        "points": [{"id": str(point.id), "payload": point.payload or {}, "vector": point.vector} for point in points],
    }


@app.post("/api/vectors/search")
async def search_vectors(body: dict):
    query = str(body.get("query", "")).strip()
    if not query:
        raise HTTPException(422, "Search query cannot be empty")
    if not await qdrant.collection_exists(settings.qdrant_collection):
        return {"query": query, "results": []}
    vector = (await embed_texts([query], "search_query"))[0]
    hits = await qdrant.query_points(
        collection_name=settings.qdrant_collection, query=vector,
        limit=max(1, min(int(body.get("limit", 10)), 50)), with_payload=True, with_vectors=True,
    )
    return {"query": query, "results": [{"id": str(hit.id), "score": hit.score, "payload": hit.payload or {}, "vector": hit.vector} for hit in hits.points]}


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
    chat_record = await session.get(Chat, body.chat_id)
    if not chat_record:
        raise HTTPException(404, "Chat not found")
    count, latest = (await session.execute(select(func.count(Document.id), func.max(Document.updated_at)).where(Document.status == "ready"))).one()
    context_limit = get_context_window_tokens()
    stored_messages = list(await session.scalars(select(Message).where(Message.chat_id == body.chat_id).order_by(Message.order)))
    messages = [{"role": item.role, "text": item.content} for item in stored_messages]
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
    rag_trace = None
    if count:
        answer, citations, cached, rag_trace = await answer_question(
            question,
            f"{count}:{latest.isoformat() if latest else ''}",
            "",
            messages[:-1],
            get_custom_behavior(),
        )
    else:
        answer, citations, cached = "Upload a document and wait for processing before asking a question.", [], False
    # Persist the actual new turn after generation succeeds; generated summaries
    # remain a context-management detail and are not stored as conversation turns.
    next_order = len(stored_messages)
    if next_order == 0:
        chat_record.name = question[:80]
    session.add_all([
        Message(chat_id=chat_record.id, role="user", content=question, order=next_order),
        Message(chat_id=chat_record.id, role="assistant", content=answer, order=next_order + 1),
    ])
    chat_record.timestamp = func.now()
    await session.commit()
    messages.append({"role": "assistant", "text": answer})
    return ChatResponse(answer=answer, citations=citations, cached=cached, messages=messages, rag_trace=rag_trace)
