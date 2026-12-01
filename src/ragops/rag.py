"""Retrieval-augmented answering: retrieve -> build prompt -> generate, each step traced."""

from __future__ import annotations

import time

from opentelemetry import trace

from ragops.llm import FailoverLLM
from ragops.schemas import AskResponse, Source, Usage
from ragops.vectorstore import VectorStore

tracer = trace.get_tracer(__name__)

SYSTEM_PROMPT = (
    "You answer questions about logistics and shipping using ONLY the provided context. "
    "If the context does not contain the answer, say you don't know. Be concise."
)


class RagPipeline:
    def __init__(self, store: VectorStore, llm: FailoverLLM, default_top_k: int) -> None:
        self.store = store
        self.llm = llm
        self.default_top_k = default_top_k

    def ask(self, question: str, top_k: int | None = None) -> AskResponse:
        started = time.perf_counter()
        k = top_k or self.default_top_k
        with tracer.start_as_current_span("rag.ask") as span:
            span.set_attribute("rag.question_chars", len(question))
            # OpenInference-style input/output, shown as Input/Output by Langfuse and Phoenix.
            span.set_attribute("input.value", question)
            # Langfuse trace-level fields: readable trace name and input on the trace list view.
            span.set_attribute("langfuse.trace.name", "rag-ask")
            span.set_attribute("langfuse.trace.input", question)
            span.set_attribute("langfuse.trace.tags", ["rag", "logistics"])
            with tracer.start_as_current_span("rag.retrieve") as rspan:
                hits = self.store.search(question, k)
                rspan.set_attribute("rag.top_k", k)
                rspan.set_attribute("rag.hits", len(hits))
            context = "\n\n".join(f"[{h.title}] {h.text}" for h in hits)
            prompt = f"Context:\n{context}\n\nQuestion: {question}"
            with tracer.start_as_current_span("rag.generate"):
                completion = self.llm.complete(SYSTEM_PROMPT, prompt)
            latency_ms = (time.perf_counter() - started) * 1000
            span.set_attribute("rag.latency_ms", latency_ms)
            span.set_attribute("gen_ai.system", completion.provider)
            span.set_attribute("output.value", completion.text)
            span.set_attribute("langfuse.trace.output", completion.text)
            span.set_attribute("rag.sources", [h.doc_id for h in hits])
        return AskResponse(
            answer=completion.text,
            sources=[
                Source(
                    doc_id=h.doc_id, title=h.title, score=round(h.score, 4), snippet=h.text[:240]
                )
                for h in hits
            ],
            provider=completion.provider,
            model=completion.model,
            latency_ms=round(latency_ms, 2),
            usage=Usage(
                input_tokens=completion.input_tokens, output_tokens=completion.output_tokens
            ),
        )
