"""Tests for Stage 9 Context Pack Generation."""

import json
from contextbridge.compressor import CompressedContext
from contextbridge.extractor import ExtractedItem
from contextbridge.generator import ContextPack, generate_context_pack
from contextbridge.scorer import ScoredItem


def test_generate_context_pack_markdown_and_json():
    """Verify dual Markdown and JSON rendering of context pack."""
    items = [
        ScoredItem(
            item=ExtractedItem(
                id="g1",
                item_type="goal",
                text="Build resilient auth system.",
                source_turn_indices=[0],
            ),
            score=0.9,
        ),
        ScoredItem(
            item=ExtractedItem(
                id="s1",
                item_type="current_state",
                text="Server listening on port 8000.",
                source_turn_indices=[2, 4],
                metadata={"superseded_notes": ["Turn 1 'Server on port 3000' superseded by Turn 4"]},
            ),
            score=0.95,
        ),
        ScoredItem(
            item=ExtractedItem(
                id="a1",
                item_type="next_action",
                text="Add rate limiting middleware.",
                source_turn_indices=[5],
            ),
            score=0.88,
        ),
    ]

    compressed = CompressedContext(
        items=items,
        total_tokens=25,
        token_budget=100,
        decisions=[],
    )

    pack = generate_context_pack(compressed, original_token_count=200)

    # 1. Verify markdown output
    md = pack.to_markdown()
    assert "# ContextBridge Context Pack" in md
    assert "## Current State" in md
    assert "## Goals & Objectives" in md
    assert "## Next Actions" in md
    assert "Server listening on port 8000." in md
    assert "superseded by Turn 4" in md

    # 2. Verify JSON output
    data = pack.to_dict()
    assert data["metadata"]["token_count"] == 25
    assert data["metadata"]["token_budget"] == 100
    assert data["metadata"]["original_tokens"] == 200
    assert data["metadata"]["compression_ratio"] == 0.125
    assert "current_state" in data["sections"]
    assert len(data["sections"]["current_state"]) == 1
    assert data["sections"]["current_state"][0]["text"] == "Server listening on port 8000."

    # Verify JSON string parses cleanly
    json_str = pack.to_json()
    parsed = json.loads(json_str)
    assert parsed["metadata"]["items_count"] == 3


def test_empty_context_pack():
    """Verify context pack generation with zero items."""
    compressed = CompressedContext(items=[], total_tokens=0, token_budget=50)
    pack = generate_context_pack(compressed, original_token_count=100)

    assert pack.token_count == 0
    assert pack.compression_ratio == 0.0
    assert len(pack.to_dict()["sections"]) == 0
    assert "# ContextBridge Context Pack" in pack.to_markdown()
