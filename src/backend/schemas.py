from datetime import datetime
from uuid import UUID

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    filename: str
    content_type: str
    status: str
    progress: int
    chunk_count: int
    error: str | None
    created_at: datetime


class ConversationMessage(BaseModel):
    role: Literal["user", "assistant"]
    text: str
    is_summary: bool = False


class ChatRequest(BaseModel):
    chat_id: UUID
    question: str


class ChatCreate(BaseModel):
    name: str = Field(default="New chat", max_length=255)


class ChatOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    name: str
    timestamp: datetime


class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    role: Literal["user", "assistant"]
    content: str
    timestamp: datetime
    chat_id: UUID
    order: int


class ContextSettings(BaseModel):
    context_window_tokens: int = Field(ge=10, le=100_000)


class BehaviorSettings(BaseModel):
    custom_behavior: str = Field(default="", max_length=2_000)


class Citation(BaseModel):
    document_id: UUID
    filename: str
    chunk_id: str
    text: str
    score: float


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]
    cached: bool = False
    messages: list[ConversationMessage] = Field(default_factory=list)
    rag_trace: dict | None = None
