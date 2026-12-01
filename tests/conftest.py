import pytest
from fastapi.testclient import TestClient

from ragops.config import Settings
from ragops.main import create_app


@pytest.fixture()
def client():
    # _env_file=None: tests never read a developer's .env, so they never call real LLMs
    # or export traces to Langfuse.
    app = create_app(Settings(_env_file=None, llm_providers=["fake"], qdrant_location=":memory:"))
    with TestClient(app) as c:
        yield c
