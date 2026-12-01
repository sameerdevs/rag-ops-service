"""Send a handful of traced /ask requests to the configured tracing backend.

Usage (with LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY in .env):
    uv run python scripts/send_demo_traces.py
Then open Langfuse -> Tracing to inspect the rag.ask / rag.retrieve / llm.attempt spans.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from ragops.config import get_settings
from ragops.main import create_app
from ragops.telemetry import resolve_otlp_target


def main() -> None:
    settings = get_settings()
    target = resolve_otlp_target(settings)
    if target is None:
        raise SystemExit("No tracing backend configured: set LANGFUSE_* keys or an OTLP endpoint.")
    print(f"Exporting traces to {target[0]}")

    rows = Path("evals/dataset.jsonl").read_text(encoding="utf-8").splitlines()
    questions = [json.loads(r)["question"] for r in rows if r.strip()][:5]
    with TestClient(create_app(settings)) as client:  # leaving the block flushes spans
        for q in questions:
            body = client.post("/ask", json={"question": q}).json()
            print(f"- {q}\n  -> {body['answer']} ({body['provider']}, {body['latency_ms']} ms)")
    print("Done. Traces should appear in your backend within a few seconds.")


if __name__ == "__main__":
    main()
