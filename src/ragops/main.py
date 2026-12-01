"""FastAPI application: /ask, /ingest, and Kubernetes-style health probes."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

from ragops.config import Settings, get_settings
from ragops.embeddings import HashingEmbedder
from ragops.llm import FailoverLLM, LLMError, build_providers
from ragops.rag import RagPipeline
from ragops.schemas import (
    AskRequest,
    AskResponse,
    HealthResponse,
    IngestDocument,
    IngestRequest,
    IngestResponse,
)
from ragops.telemetry import flush_tracing, setup_tracing
from ragops.vectorstore import VectorStore


def load_docs_from_dir(path: str) -> list[IngestDocument]:
    docs = []
    for file in sorted(Path(path).glob("*.md")):
        text = file.read_text(encoding="utf-8")
        title = text.splitlines()[0].lstrip("# ").strip() if text else file.stem
        docs.append(IngestDocument(doc_id=file.stem, title=title, text=text))
    return docs


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        setup_tracing(settings)
        store = VectorStore(
            settings.qdrant_location,
            settings.qdrant_collection,
            HashingEmbedder(settings.embedding_dim),
        )
        seed = load_docs_from_dir(settings.docs_dir)
        if seed:
            store.upsert(seed)
        llm = FailoverLLM(
            build_providers(settings),
            max_retries=settings.llm_max_retries,
            base_delay_s=settings.llm_retry_base_delay_s,
        )
        app.state.store = store
        app.state.pipeline = RagPipeline(store, llm, settings.top_k)
        app.state.ready = True
        yield
        app.state.ready = False
        flush_tracing()

    app = FastAPI(title="ragops", version="0.1.0", lifespan=lifespan)
    FastAPIInstrumentor.instrument_app(app, excluded_urls="healthz,readyz")

    @app.get("/healthz", response_model=HealthResponse)
    def healthz() -> HealthResponse:
        """Liveness: the process is up."""
        return HealthResponse(status="ok")

    @app.get("/readyz", response_model=HealthResponse)
    def readyz(request: Request) -> JSONResponse:
        """Readiness: dependencies (vector store) are reachable."""
        store: VectorStore | None = getattr(request.app.state, "store", None)
        qdrant_ok = bool(store and store.ping())
        body = HealthResponse(
            status="ok" if qdrant_ok else "degraded",
            checks={"qdrant": "ok" if qdrant_ok else "unreachable"},
        )
        return JSONResponse(body.model_dump(), status_code=200 if qdrant_ok else 503)

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(req: IngestRequest, request: Request) -> IngestResponse:
        return IngestResponse(chunks_indexed=request.app.state.store.upsert(req.documents))

    @app.post("/ask", response_model=AskResponse)
    def ask(req: AskRequest, request: Request) -> AskResponse:
        try:
            return request.app.state.pipeline.ask(req.question, req.top_k)
        except LLMError as exc:
            raise HTTPException(status_code=503, detail="LLM providers unavailable") from exc

    return app


app = create_app()
