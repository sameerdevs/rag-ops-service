"""Pydantic request/response contracts for the public API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=10)


class Source(BaseModel):
    doc_id: str
    title: str
    score: float
    snippet: str


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    provider: str
    model: str
    latency_ms: float
    usage: Usage


class IngestDocument(BaseModel):
    doc_id: str = Field(min_length=1, max_length=200)
    title: str = Field(min_length=1, max_length=300)
    text: str = Field(min_length=1)


class IngestRequest(BaseModel):
    documents: list[IngestDocument] = Field(min_length=1, max_length=500)


class IngestResponse(BaseModel):
    chunks_indexed: int


class HealthResponse(BaseModel):
    status: str
    checks: dict[str, str] = {}
