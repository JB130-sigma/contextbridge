"""Tests for Milestone 2: Handoff prompt builder, non-droppable anchors, and target window warnings."""

from fastapi.testclient import TestClient
from contextbridge.api import app
from contextbridge.handoff import (
    FIXED_RULES_FOR_CONTINUING,
    build_handoff_prompt,
    _deduplicate_code_artifacts,
)
from contextbridge.parser import Turn, parse_transcript


def test_handoff_prompt_sections():
    """Verify that all structured sections are generated in the handoff prompt."""
    transcript = """
    User: Goal: migrate database from SQLite to PostgreSQL.
    Assistant: Decision: use asyncpg driver for connection pooling.
    User: Constraint: zero downtime during migration cutover.
    Assistant: Status: finished 60% of table migrations.
    User: Next step: execute `alembic upgrade head` on port 5432. [ ] TODO: verify indexes.
    ```python
    # db.py
    import asyncpg
    ```
    """
    turns = parse_transcript(transcript)
    result = build_handoff_prompt(turns=turns, budget=1500, target_model="claude-3-5-sonnet")

    md = result.markdown
    assert "# TASK HANDOFF PROMPT" in md
    assert "## GOAL" in md
    assert "## CURRENT STATE" in md
    assert "## KEY FACTS (Verbatim)" in md
    assert "## DECISIONS & REASONS" in md
    assert "## OPEN TASKS" in md
    assert "## RULES FOR CONTINUING" in md

    # Verify specific items
    assert "PostgreSQL" in md
    assert "asyncpg" in md
    assert "alembic upgrade head" in md
    assert "RULES FOR CONTINUING" in md
    assert result.handoff_tokens > 0
    assert result.original_tokens > 0


def test_key_facts_and_rules_anchoring_under_tight_budget():
    """Verify that KEY FACTS and RULES FOR CONTINUING are strictly anchored and never dropped."""
    transcript = """
    User: Goal: build offline search index.
    Endpoint is https://search.internal/v1 on port 9200.
    Alembic migrations in `migrations/env.py`.
    ```bash
    python -m pytest tests/
    ```
    """
    turns = parse_transcript(transcript)
    # Extremely tight budget
    tight_result = build_handoff_prompt(turns=turns, budget=50)

    # Mandatory anchors must survive even under extreme budget pressure
    assert "## KEY FACTS (Verbatim)" in tight_result.markdown
    assert "## RULES FOR CONTINUING" in tight_result.markdown
    assert "https://search.internal/v1" in tight_result.markdown or "port 9200" in tight_result.markdown
    assert "1. Rely strictly on the facts" in tight_result.markdown


def test_code_artifact_deduplication():
    """Verify that only the latest version of duplicate code blocks is preserved."""
    turns = [
        Turn(
            index=0,
            role="assistant",
            text="First version:",
            metadata={"code_blocks": [{"language": "python", "code": "# service.py\ndef run():\n    return 1"}]},
        ),
        Turn(
            index=1,
            role="assistant",
            text="Updated version:",
            metadata={"code_blocks": [{"language": "python", "code": "# service.py\ndef run():\n    return 2"}]},
        ),
    ]
    artifacts = _deduplicate_code_artifacts(turns)
    assert len(artifacts) == 1
    assert "return 2" in artifacts[0]["code"]
    assert artifacts[0]["turn_index"] == 1


def test_target_window_utilization_warning():
    """Verify that warnings trigger when handoff exceeds 30% of target context window."""
    turns = [
        Turn(
            index=0,
            role="user",
            text="Goal: test context window alert. " + ("A " * 1500),
        )
    ]
    # For a small 4k model (4096 tokens), > 1228 tokens exceeds 30%
    result_small = build_handoff_prompt(turns=turns, budget=3000, target_model="local-ollama-4k")
    assert result_small.warning is not None
    assert "30%" in result_small.warning or "exceeds" in result_small.warning

    # For Claude 200k, the same prompt is way below 30% (< 1%)
    result_large = build_handoff_prompt(turns=turns, budget=3000, target_model="claude-3-5-sonnet")
    assert result_large.warning is None


def test_api_handoff_endpoint():
    """Verify the /api/handoff endpoint returns structured data."""
    client = TestClient(app)
    payload = {
        "transcript": "User: Goal: deploy microservice.\nAssistant: Decision: use Docker.",
        "budget": 1000,
        "target_model": "gpt-4o",
    }
    response = client.post("/api/handoff", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "markdown" in data
    assert "handoff_tokens" in data
    assert "window_utilization" in data
    assert data["target_model"] == "gpt-4o"
    assert "RULES FOR CONTINUING" in data["markdown"]
