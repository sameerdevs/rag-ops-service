from ragops.embeddings import HashingEmbedder, chunk_text


def test_embeddings_are_deterministic_and_normalised():
    e = HashingEmbedder(64)
    a, b = e.embed(["customs clearance delay", "customs clearance delay"])
    assert a == b
    assert abs(sum(v * v for v in a) - 1.0) < 1e-9


def test_chunking_overlaps_and_covers_text():
    words = [f"w{i}" for i in range(250)]
    chunks = chunk_text(" ".join(words), max_words=100, overlap=20)
    assert len(chunks) == 3
    assert chunks[0].split()[-20:] == chunks[1].split()[:20]
    assert chunks[-1].split()[-1] == "w249"
