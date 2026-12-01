# rag-ops-service

[![CI](https://github.com/sameerdevs/rag-ops-service/actions/workflows/ci.yml/badge.svg)](https://github.com/sameerdevs/rag-ops-service/actions/workflows/ci.yml)

A small **retrieval-augmented generation (RAG) service built the way production AI services are run**: typed API contracts, provider failover, health probes, distributed tracing and an evaluation gate in CI. The demo domain is a logistics knowledge base (Incoterms, customs documents, tracking statuses, dangerous goods, warehouse KPIs).

> **Status: active work in progress.** The service, tests, tracing, Docker setup and eval gate work today. Kubernetes/Helm, GitOps and richer evaluations are on the [roadmap](#roadmap).

## What it shows

| Concern | How it is handled |
|---|---|
| API and contracts | **FastAPI** + **Pydantic v2** models with input validation; typed settings via `pydantic-settings` |
| Retrieval | Chunking with overlap, embeddings, **Qdrant** vector search (embedded mode or server), idempotent re-ingestion |
| Reliability | Ordered **provider failover** (OpenAI → Gemini → offline fallback), bounded **retries with exponential backoff** on transient errors only (timeouts, 429, 5xx), timeouts on every call |
| Health | `/healthz` (liveness) and `/readyz` (readiness, checks Qdrant) for Kubernetes probes |
| Observability | **OpenTelemetry** spans for `rag.retrieve`, `rag.generate` and every LLM attempt, with `gen_ai.*` attributes (provider, model, tokens) and latency. Exports over OTLP to **Langfuse**, **Arize Phoenix**, Jaeger, etc. |
| Evaluation | `evals/` dataset + script reporting retrieval hit rate, answer keyword accuracy and p50/p95 latency. **CI fails if quality drops below thresholds.** |
| Delivery | Multi-stage, non-root **Docker** image, `docker compose` with a Qdrant server, **GitHub Actions** for lint, type-check, tests, eval gate and image build |

## Architecture

```
            ┌──────────────── FastAPI (ragops) ────────────────┐
 POST /ask ─▶ validate (Pydantic) ─▶ retrieve ─▶ generate ──────┼─▶ answer + sources + usage + latency
            │                         │            │           │
            │                    Qdrant top-k   FailoverLLM    │
            │                                   openai → gemini → fallback
            │                                   (retry + backoff per provider)
            └───────── OpenTelemetry spans ──▶ OTLP ──▶ Langfuse / Phoenix
```

## Quick start

```bash
uv sync
uv run uvicorn ragops.main:app --reload
curl -X POST localhost:8000/ask -H "content-type: application/json" \
     -d '{"question": "Who pays import duties under DDP?"}'
```

Without API keys the service uses a deterministic offline provider, so everything runs locally and in CI. To use real models, copy `.env.example` to `.env` and set:

```bash
RAGOPS_LLM_PROVIDERS='["openai","gemini","fake"]'   # order = failover order
RAGOPS_OPENAI_API_KEY=...
RAGOPS_GEMINI_API_KEY=...
```

### With Docker (API + Qdrant server)

```bash
docker compose up --build
```

### Tracing to Langfuse

Put your Langfuse project keys in `.env` (the standard Langfuse variable names work):

```bash
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com   # or https://us.cloud.langfuse.com / self-hosted
```

The service derives the OTLP endpoint and auth header itself, so no Langfuse SDK is needed and the same code can export to Arize Phoenix or Jaeger by setting `RAGOPS_OTEL_EXPORTER_OTLP_ENDPOINT` instead. Send a few demo traces:

```bash
uv run python scripts/send_demo_traces.py
```

Each request becomes one trace: `POST /ask` → `rag.ask` (question in, answer out, source documents) → `rag.retrieve` (top-k, hit count) → `rag.generate` → one `llm.attempt` span per provider attempt (provider, model, token usage, retry and error details). Failovers show up as several `llm.attempt` spans in one trace.

![A rag-ask trace in Langfuse: span tree on the left, question and grounded answer on the right](docs/langfuse-trace.png)

*A real trace in Langfuse Cloud, produced by `scripts/send_demo_traces.py` with the offline provider (hence near-zero latency and no token counts).*

Set `RAGOPS_OTEL_CONSOLE=true` to print spans locally instead.

## Tests and evaluation

```bash
uv run pytest -q              # API, failover/retry logic, embeddings, chunking
uv run python evals/run_eval.py   # eval gate: exits 1 below thresholds
```

## Roadmap

- [ ] Helm chart with liveness/readiness probes, resource limits and HPA; deploy to a `kind` cluster in CI
- [ ] GitOps: Kustomize overlays (dev/prod) and an Argo CD `Application`
- [ ] Kubernetes `CronJob` for scheduled re-indexing and batch evaluation
- [ ] Neural embeddings (e.g. `fastembed`) behind the existing `Embedder` interface
- [ ] LLM-as-judge faithfulness and relevance scores; push eval runs to Langfuse datasets and MLflow
- [ ] Cost per request from token usage; alerting on error rate and p95 latency

## Project layout

```
src/ragops/
  main.py         FastAPI app, routes, health probes
  rag.py          retrieve -> prompt -> generate pipeline (traced)
  llm.py          providers, retries, failover
  vectorstore.py  Qdrant wrapper
  embeddings.py   embedder + chunking
  telemetry.py    OpenTelemetry setup
  config.py       typed settings
evals/            eval dataset and gate script
tests/            pytest suite
data/docs/        sample logistics knowledge base (written for this demo)
```
