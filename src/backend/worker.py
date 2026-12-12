from pathlib import Path
from uuid import UUID, uuid5, NAMESPACE_URL

from arq.connections import RedisSettings
from pypdf import PdfReader

from backend.config import settings
from backend.database import SessionLocal
from backend.models import Document
from backend.services import embed_texts, ensure_collection, qdrant, remove_document_vectors, split_text
from qdrant_client import models


def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    if suffix in {".txt", ".md", ".csv"}:
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".docx":
        from docx import Document as WordDocument
        return "\n".join(p.text for p in WordDocument(path).paragraphs)
    raise ValueError("Supported file types are PDF, DOCX, TXT, MD, and CSV")


async def ingest_document(ctx: dict, document_id: str) -> None:
    doc_id = UUID(document_id)
    async with SessionLocal() as session:
        document = await session.get(Document, doc_id)
        if document is None or document.status == "deleting":
            return
        document.status, document.progress, document.error = "processing", 5, None
        await session.commit()
        path, filename = Path(document.file_path), document.filename
    try:
        text = extract_text(path)
        if not text.strip():
            raise ValueError("No readable text was found in the document")
        chunks = split_text(text)
        async with SessionLocal() as session:
            document = await session.get(Document, doc_id)
            document.progress = 20
            await session.commit()
        vectors = []
        for offset in range(0, len(chunks), 96):
            vectors.extend(await embed_texts(chunks[offset:offset + 96], "search_document"))
            async with SessionLocal() as session:
                document = await session.get(Document, doc_id)
                document.progress = min(85, 20 + int(65 * len(vectors) / len(chunks)))
                await session.commit()
        await ensure_collection(len(vectors[0]))
        async with SessionLocal() as session:
            document = await session.get(Document, doc_id)
            if document is None or document.status == "deleting":
                return
        await qdrant.upsert(
            collection_name=settings.qdrant_collection,
            wait=True,
            points=[models.PointStruct(
                id=str(uuid5(NAMESPACE_URL, f"{doc_id}:{index}")), vector=vector,
                payload={"document_id": str(doc_id), "filename": filename, "chunk_id": str(index), "text": chunk},
            ) for index, (chunk, vector) in enumerate(zip(chunks, vectors))],
        )
        async with SessionLocal() as session:
            document = await session.get(Document, doc_id)
            if document is None or document.status == "deleting":
                await remove_document_vectors(doc_id)
                return
            document.status, document.progress, document.chunk_count = "ready", 100, len(chunks)
            await session.commit()
    except Exception as exc:
        async with SessionLocal() as session:
            document = await session.get(Document, doc_id)
            if document:
                document.status, document.progress = "failed", 0
                document.error = str(exc)[:1000]
                await session.commit()


async def delete_document(ctx: dict, document_id: str) -> None:
    doc_id = UUID(document_id)
    async with SessionLocal() as session:
        document = await session.get(Document, doc_id)
        file_path = Path(document.file_path) if document else None
    await remove_document_vectors(doc_id)
    if file_path:
        file_path.unlink(missing_ok=True)
    async with SessionLocal() as session:
        document = await session.get(Document, doc_id)
        if document:
            await session.delete(document)
            await session.commit()


class WorkerSettings:
    functions = [ingest_document, delete_document]
    redis_settings = RedisSettings.from_dsn(settings.redis_url)
    max_jobs = 2
    job_timeout = 600
