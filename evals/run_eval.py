"""Offline evaluation gate.

Runs every question in evals/dataset.jsonl through the real pipeline and reports:
- retrieval hit rate @k: the expected document is among the retrieved sources
- keyword accuracy: the answer contains the expected keywords (a cheap proxy for correctness)
- p50 / p95 latency

Exits non-zero if a metric falls below its threshold, so CI blocks regressions.
Next step (roadmap): LLM-as-judge faithfulness scores and pushing results to Langfuse/MLflow.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from ragops.config import Settings
from ragops.main import create_app


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="evals/dataset.jsonl")
    parser.add_argument("--min-hit-rate", type=float, default=0.8)
    parser.add_argument("--min-keyword-acc", type=float, default=0.6)
    parser.add_argument("--out", default="evals/results.json")
    args = parser.parse_args()

    lines = Path(args.dataset).read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    app = create_app(Settings(_env_file=None, llm_providers=["fake"]))
    hits, keyword_ok = 0, 0
    latencies: list[float] = []
    details = []
    with TestClient(app) as client:
        for row in rows:
            resp = client.post("/ask", json={"question": row["question"]}).json()
            doc_ids = [s["doc_id"] for s in resp["sources"]]
            hit = row["expected_doc"] in doc_ids
            kw = all(k in resp["answer"].lower() for k in row["expected_keywords"])
            hits += hit
            keyword_ok += kw
            latencies.append(resp["latency_ms"])
            details.append(
                {
                    **row,
                    "retrieved": doc_ids,
                    "answer": resp["answer"],
                    "hit": hit,
                    "keyword_match": kw,
                }
            )

    n = len(rows)
    latencies.sort()
    summary = {
        "n": n,
        "retrieval_hit_rate": round(hits / n, 3),
        "keyword_accuracy": round(keyword_ok / n, 3),
        "latency_p50_ms": round(statistics.median(latencies), 2),
        "latency_p95_ms": round(latencies[max(0, int(0.95 * n) - 1)], 2),
    }
    out = {"summary": summary, "details": details}
    Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    failed = []
    if summary["retrieval_hit_rate"] < args.min_hit_rate:
        failed.append(f"retrieval_hit_rate {summary['retrieval_hit_rate']} < {args.min_hit_rate}")
    if summary["keyword_accuracy"] < args.min_keyword_acc:
        failed.append(f"keyword_accuracy {summary['keyword_accuracy']} < {args.min_keyword_acc}")
    if failed:
        print("EVAL GATE FAILED: " + "; ".join(failed), file=sys.stderr)
        return 1
    print("Eval gate passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
