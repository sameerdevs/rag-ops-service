def test_healthz(client):
    assert client.get("/healthz").json() == {"status": "ok", "checks": {}}


def test_readyz_reports_qdrant(client):
    resp = client.get("/readyz")
    assert resp.status_code == 200
    assert resp.json()["checks"]["qdrant"] == "ok"


def test_ask_returns_answer_and_sources(client):
    resp = client.post("/ask", json={"question": "Who pays import duties under DDP?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["sources"][0]["doc_id"] == "incoterms-basics"
    assert "seller" in body["answer"].lower()
    assert body["provider"] == "fake"
    assert body["latency_ms"] >= 0


def test_ask_validates_input(client):
    assert client.post("/ask", json={"question": "hi"}).status_code == 422
    assert client.post("/ask", json={"question": "valid question", "top_k": 99}).status_code == 422


def test_ingest_is_idempotent(client):
    doc = {"doc_id": "returns", "title": "Returns", "text": "Return labels can be printed online."}
    first = client.post("/ingest", json={"documents": [doc]}).json()["chunks_indexed"]
    second = client.post("/ingest", json={"documents": [doc]}).json()["chunks_indexed"]
    assert first == second == 1
    resp = client.post("/ask", json={"question": "Can return labels be printed online?"}).json()
    assert resp["sources"][0]["doc_id"] == "returns"
