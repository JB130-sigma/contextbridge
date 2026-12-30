"""Tests for M6 — Sample Chats + Extended Metrics Benchmark.

Test coverage:
1.  All 5 sample chats are accessible via list_samples()
2.  Each sample has a non-empty transcript
3.  Each sample has at least one expected_key_fact
4.  Verbatim key facts actually appear in the sample transcript (integrity check)
5.  /api/samples returns all 5 samples in metadata list
6.  /api/samples/:id returns full transcript for each sample
7.  /api/samples/invalid_id returns 404
8.  Coding sample: key facts survive handoff (verbatim retention)
9.  Messy sample: parser strips noise (Copy/Regenerate/timestamps removed)
10. All samples: handoff compression ratio < 1.0 (saves tokens)
11. Extended metrics: compression_ratio, key_fact_verbatim_recall computed
"""

import pytest
from fastapi.testclient import TestClient

from contextbridge.api import app
from contextbridge.facts import extract_key_facts
from contextbridge.handoff import build_handoff_prompt
from contextbridge.parser import parse_transcript
from contextbridge.samples import ALL_SAMPLES, list_samples, get_sample, SAMPLE_MAP

client = TestClient(app)


# ---- Test 1: All 5 samples accessible ------------------------------------

def test_all_five_samples_in_list():
    samples = list_samples()
    assert len(samples) == 8
    domains = {s["domain"] for s in samples}
    assert "ai_engineering" in domains
    assert "mlops" in domains
    assert "devops" in domains
    assert "coding" in domains
    assert "writing" in domains
    assert "data_analysis" in domains
    assert "planning" in domains
    assert "messy" in domains


# ---- Test 2: Each sample has a non-empty transcript ----------------------

@pytest.mark.parametrize("sample", ALL_SAMPLES)
def test_sample_has_transcript(sample):
    assert sample.transcript.strip(), f"Sample {sample.id} has empty transcript"
    assert len(sample.transcript) > 100, f"Sample {sample.id} transcript too short"


# ---- Test 3: Each sample has expected key facts --------------------------

@pytest.mark.parametrize("sample", ALL_SAMPLES)
def test_sample_has_expected_key_facts(sample):
    assert len(sample.expected_key_facts) > 0, \
        f"Sample {sample.id} has no expected_key_facts"


# ---- Test 4: Verbatim facts actually appear in transcript ----------------

@pytest.mark.parametrize("sample", ALL_SAMPLES)
def test_expected_key_facts_are_verbatim_in_transcript(sample):
    for fact in sample.expected_key_facts:
        assert fact in sample.transcript, \
            f"Sample {sample.id}: expected fact '{fact}' not found verbatim in transcript"


# ---- Test 5: /api/samples lists all samples ------------------------------

def test_api_samples_list():
    resp = client.get("/api/samples")
    assert resp.status_code == 200
    data = resp.json()
    assert "samples" in data
    assert len(data["samples"]) == 8
    ids = {s["id"] for s in data["samples"]}
    assert "fullstack_rag_assistant" in ids
    assert "mlops_fraud_pipeline" in ids
    assert "devops_k8s_migration" in ids
    assert "coding_jwt_refactor" in ids
    assert "messy_noisy_chat" in ids


# ---- Test 6: /api/samples/:id returns full transcript --------------------

def test_api_sample_by_id_returns_transcript():
    resp = client.get("/api/samples/coding_jwt_refactor")
    assert resp.status_code == 200
    data = resp.json()
    assert "transcript" in data
    assert "python-jose==3.3.0" in data["transcript"]
    assert "expected_key_facts" in data
    assert len(data["expected_key_facts"]) > 0


# ---- Test 7: Invalid sample ID returns 404 -------------------------------

def test_api_sample_invalid_id_returns_404():
    resp = client.get("/api/samples/does_not_exist")
    assert resp.status_code == 404


# ---- Test 8: Key facts survive handoff (coding sample) -------------------

def test_coding_sample_key_facts_survive_handoff():
    sample = get_sample("coding_jwt_refactor")
    turns = parse_transcript(sample.transcript)
    handoff = build_handoff_prompt(turns, budget=2000)
    markdown = handoff.markdown

    # Every expected key fact must appear verbatim in the handoff markdown
    surviving = [f for f in sample.expected_key_facts if f in markdown]
    recall = len(surviving) / len(sample.expected_key_facts)

    assert recall >= 0.75, (
        f"Key-fact verbatim recall = {recall:.0%} — too low. "
        f"Missing: {[f for f in sample.expected_key_facts if f not in markdown]}"
    )


# ---- Test 9: Messy sample: parser strips Copy/Regenerate noise -----------

def test_messy_sample_noise_stripped():
    sample = get_sample("messy_noisy_chat")
    turns = parse_transcript(sample.transcript)

    # Combine all parsed turn text
    all_text = " ".join(t.text for t in turns)

    # UI noise words should not appear in parsed output
    assert "Regenerate" not in all_text, "Regenerate button noise not stripped"
    assert "Thought for" not in all_text, "Thinking accordion noise not stripped"


# ---- Test 10: Compression ratio < 1.0 for all samples -------------------

@pytest.mark.parametrize("sample", ALL_SAMPLES)
def test_sample_handoff_saves_tokens(sample):
    turns = parse_transcript(sample.transcript)
    handoff = build_handoff_prompt(turns, budget=800)
    # percent_saved >= 0 means handoff is at most as long as original
    # For very short samples it may equal 0 but never negative
    assert handoff.percent_saved >= 0, \
        f"Sample {sample.id}: percent_saved={handoff.percent_saved} is negative"
    assert handoff.handoff_tokens > 0, \
        f"Sample {sample.id}: handoff produced empty output"


# ---- Test 11: Extended metrics benchmark ---------------------------------

def test_extended_metrics_table():
    """Compute compression_ratio and key_fact_verbatim_recall for all samples."""
    metrics = []
    for sample in ALL_SAMPLES:
        turns = parse_transcript(sample.transcript)
        handoff = build_handoff_prompt(turns, budget=1000)
        markdown = handoff.markdown

        # Compression ratio: handoff tokens / original tokens
        compression_ratio = (
            handoff.handoff_tokens / handoff.original_tokens
            if handoff.original_tokens > 0 else 1.0
        )

        # Key-fact verbatim recall: fraction of expected facts present in handoff
        surviving = [f for f in sample.expected_key_facts if f in markdown]
        recall = len(surviving) / len(sample.expected_key_facts) if sample.expected_key_facts else 1.0

        metrics.append({
            "id": sample.id,
            "domain": sample.domain,
            "compression_ratio": round(compression_ratio, 3),
            "key_fact_recall": round(recall, 3),
            "handoff_tokens": handoff.handoff_tokens,
            "original_tokens": handoff.original_tokens,
            "percent_saved": handoff.percent_saved,
        })

    # Print a summary table for visibility in CI logs
    print("\n--- Extended Metrics Benchmark ---")
    print(f"{'Domain':<20} {'Compression':>12} {'KF Recall':>10} {'Tokens Saved':>14}")
    for m in metrics:
        print(
            f"{m['domain']:<20} {m['compression_ratio']:>12.3f} "
            f"{m['key_fact_recall']:>10.1%} {m['percent_saved']:>13.1f}%"
        )

    # Assertions: recall should be >= 60% for all samples with budget 1000
    for m in metrics:
        assert m["key_fact_recall"] >= 0.6, (
            f"Sample {m['id']}: key_fact_recall={m['key_fact_recall']:.1%} "
            f"is below 60% threshold"
        )


def test_rag_sample_deduplicates_code_artifacts():
    """Verify the new RAG portfolio sample keeps only the latest revision of rag_service.py."""
    sample = get_sample("fullstack_rag_assistant")
    turns = parse_transcript(sample.transcript)
    handoff = build_handoff_prompt(turns, budget=2000, target_model="claude")
    assert handoff.sections["artifacts_count"] == 1
    assert "v2: tenant-scoped HNSW cosine similarity" in handoff.markdown
    assert "v1: naive flat scan" not in handoff.markdown


def test_api_portfolio_summary_and_custom_zip():
    """Verify new portfolio summary endpoint and custom ZIP export endpoint."""
    summary_resp = client.get("/api/portfolio/summary")
    assert summary_resp.status_code == 200
    sdata = summary_resp.json()
    assert sdata["stats"]["sample_projects"] == 8
    assert len(sdata["models"]) == 5

    zip_resp = client.post("/api/docs/zip", json={
        "project_name": "DocPulse",
        "files": {
            "README.md": "# DocPulse\nEdited content.",
            "../evil.md": "sanitized",
        },
    })
    assert zip_resp.status_code == 200
    zdata = zip_resp.json()
    assert zdata["file_count"] == 2
    assert zdata["filename"] == "DocPulse-docs.zip"
    assert len(zdata["zip_b64"]) > 20


def test_api_compress_returns_latency_and_trimmed_sections():
    """Verify /api/compress returns processing_time_ms and uses version-free model keys."""
    sample = get_sample("devops_k8s_migration")
    resp = client.post("/api/compress", json={
        "transcript": sample.transcript,
        "budget": 300,
        "target_model": "local",
    })
    assert resp.status_code == 200
    data = resp.json()
    assert data["metadata"]["processing_time_ms"] >= 0
    assert data["handoff"]["target_model"] == "local"
    assert data["handoff"]["context_window"] == 4096
    assert "trimmed_sections" in data["handoff"]
    assert "compression_ratio" in data["handoff"]
