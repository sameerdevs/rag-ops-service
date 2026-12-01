import pytest
from fastapi.testclient import TestClient

from ragops.config import Settings
from ragops.main import create_app


@pytest.fixture()
def client():
    app = create_app(Settings(llm_providers=["fake"], qdrant_location=":memory:"))
    with TestClient(app) as c:
        yield c
