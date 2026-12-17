import os
import sys
import tempfile
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

# Isolated temp DB + force both model artifacts absent, so tests exercise
# the honest fallback paths (503 alphabet / pipeline-ready dynamic)
# deterministically, regardless of what the ML agent has produced.
_tmp = tempfile.mkdtemp(prefix="isharaai-test-")
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp}/test.db"
os.environ["SECRET_KEY"] = "test-secret"
os.environ["ALPHABET_MODEL_PATH"] = "/nonexistent/isharaai_alphabet.onnx"
os.environ["DYNAMIC_MODEL_PATH"] = "/nonexistent/isharaai_lstm.onnx"
os.environ.pop("MODEL_PATH", None)

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


@pytest.fixture(scope="session")
def client():
    with TestClient(app) as test_client:
        yield test_client


def auth_headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(scope="session")
def demo_token(client):
    resp = client.post("/api/auth/login", json={
        "email": "demo@isharaai.pk", "password": "Demo123!"})
    assert resp.status_code == 200, resp.text
    return resp.json()["token"]


@pytest.fixture(scope="session")
def admin_token(client):
    resp = client.post("/api/auth/login", json={
        "email": "admin@isharaai.pk", "password": "Admin123!"})
    assert resp.status_code == 200, resp.text
    return resp.json()["token"]
