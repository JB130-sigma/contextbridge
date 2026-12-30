"""Tests for Milestone 3: Fidelity check, verbatim verification, and semantic faithfulness."""

from fastapi.testclient import TestClient
from contextbridge.api import app
from contextbridge.embeddings import SyntheticEmbedder
from contextbridge.fidelity import (
    FidelityReport,
    _split_into_content_sentences,
    check_fidelity,
)
from contextbridge.handoff import build_handoff_prompt
from contextbridge.parser import parse_transcript


def test_split_into_content_sentences():
    """Verify that markdown headers, code fences, and rules are excluded from sentence checking."""
    md = """# TASK HANDOFF PROMPT
> Metadata: Tokens 100

## GOAL
- We are migrating the database to PostgreSQL.
- Aim is zero downtime.

```python
import psycopg2
```

## RULES FOR CONTINUING
1. Rely strictly on the facts provided above.
"""
    sentences = _split_into_content_sentences(md)
    assert len(sentences) == 2
    assert "We are migrating the database to PostgreSQL." in sentences
    assert "Aim is zero downtime." in sentences
    assert not any("RULES FOR CONTINUING" in s for s in sentences)
    assert not any("import psycopg2" in s for s in sentences)


def test_verbatim_fact_verification_target_100():
    """Verify that genuine extracted key facts achieve 100% verbatim accuracy."""
    transcript = """
    User: Deploy to https://api.gateway.internal/v1 on port 8000.
    Config file is in `configs/app.yaml`.
    Use Python 3.11.3 and FastAPI.
    """
    turns = parse_transcript(transcript)
    handoff = build_handoff_prompt(turns=turns, budget=1000)

    # Use SyntheticEmbedder for fast offline execution
    embedder = SyntheticEmbedder(dimension=32)
    report = check_fidelity(source=turns, handoff_markdown=handoff.markdown, embedder=embedder)

    assert report.verbatim_accuracy_score == 1.0
    assert report.key_fact_retention_rate >= 0.80
    assert len(report.facts_verified) > 0
    # Every verified fact in the report must be verbatim in the source
    for item in report.facts_verified:
        assert item.is_verbatim_in_source is True


def test_sentence_similarity_detects_unsupported_claim():
    """Verify that an unsupported alien claim is flagged as low similarity."""
    source_text = """
    User: Goal is to migrate auth DB to PostgreSQL using Alembic.
    Assistant: Constraint is zero downtime.
    """
    # Create handoff with an injected ungrounded hallucination
    unsupported_handoff = """# TASK HANDOFF PROMPT
## GOAL
- Goal is to migrate auth DB to PostgreSQL using Alembic.
- Yesterday the astronaut landed on Mars for vacation.
## RULES FOR CONTINUING
1. Rely strictly on facts.
"""
    # Test with default embedder (FastEmbed BAAI/bge-small-en-v1.5)
    report = check_fidelity(source=source_text, handoff_markdown=unsupported_handoff)

    assert len(report.sentence_faithfulness) >= 2
    # Find the alien sentence
    alien_items = [
        item for item in report.sentence_faithfulness if "Mars" in item.sentence
    ]
    assert len(alien_items) == 1
    assert alien_items[0].is_low_confidence is True
    assert alien_items[0].max_similarity < 0.55


def test_coverage_and_cost_savings_calculation():
    """Verify token savings and estimated monetary savings at $3/1M tokens."""
    source_text = "Word " * 2000  # ~2000 tokens
    handoff_text = "Word " * 500   # ~500 tokens
    embedder = SyntheticEmbedder(dimension=16)

    report = check_fidelity(source=source_text, handoff_markdown=handoff_text, embedder=embedder)
    assert report.original_tokens > report.handoff_tokens
    assert report.tokens_saved > 0
    assert report.percent_saved > 50.0
    assert report.estimated_cost_saved > 0.0


def test_api_fidelity_endpoint():
    """Verify the /api/fidelity endpoint returns a complete report."""
    client = TestClient(app)
    payload = {
        "transcript": "User: Deploy service to port 8080.\nAssistant: Done.",
        "handoff_markdown": "## GOAL\n- Deploy service to port 8080.\n## RULES FOR CONTINUING\n1. Rely strictly on facts.",
    }
    response = client.post("/api/fidelity", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "verbatim_accuracy_score" in data
    assert "mean_faithfulness_score" in data
    assert "coverage_score" in data
    assert "estimated_cost_saved" in data
    assert data["verbatim_accuracy_score"] == 1.0
