"""Tests for Stage 13 UI and API Backend."""

from pathlib import Path
from starlette.testclient import TestClient
from contextbridge.api import app


def test_api_health():
    """Verify health endpoint."""
    client = TestClient(app)
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_api_sample():
    """Verify sample conversation retrieval."""
    client = TestClient(app)
    resp = client.get("/api/sample")
    assert resp.status_code == 200
    data = resp.json()
    assert "transcript" in data
    assert "references" in data
    assert len(data["references"]) > 0


def test_api_compress():
    """Verify compression endpoint produces context pack, baselines, and evaluation."""
    client = TestClient(app)
    payload = {
        "transcript": "User: Goal: build cache.\nAssistant: Decided: use Redis.\nUser: Must not exceed 100ms latency.",
        "budget": 200,
    }
    resp = client.post("/api/compress", json=payload)
    assert resp.status_code == 200
    data = resp.json()

    assert "context_pack" in data
    assert "context_pack_markdown" in data
    assert "baselines" in data
    assert "evaluation" in data
    assert data["context_pack"]["metadata"]["token_count"] <= 200


def test_react_static_assets_exist():
    """Verify React single-page UI HTML file exists."""
    static_file = Path("src/contextbridge/static/index.html")
    assert static_file.exists()
    content = static_file.read_text(encoding="utf-8")
    assert "React" in content
    assert "ContextBridge" in content
