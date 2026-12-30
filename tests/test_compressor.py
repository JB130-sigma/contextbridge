"""Tests for Stage 8 Token-Budget Compression."""

from contextbridge.compressor import (
    CompressedContext,
    CompressionDecision,
    compress_to_budget,
    count_tokens,
)
from contextbridge.extractor import ExtractedItem
from contextbridge.scorer import ScoredItem


def test_count_tokens():
    """Verify basic token counting."""
    assert count_tokens("") == 0
    assert count_tokens("hello world") == 2
    assert count_tokens("user.name = 'alice';") >= 5


def test_compress_to_budget_guarantee():
    """Verify total tokens strictly remain within the specified budget."""
    items = [
        ScoredItem(
            item=ExtractedItem(id=f"item_{i}", item_type="decision", text=f"Decision {i} regarding system configuration and architecture parameters.", source_turn_indices=[i]),
            score=0.9 - (i * 0.05),
        )
        for i in range(15)
    ]
    budget = 40
    res = compress_to_budget(items, budget=budget)

    assert res.total_tokens <= budget
    assert len(res.items) > 0
    assert len(res.decisions) == 15
    actions = {d.action for d in res.decisions}
    assert "kept" in actions
    assert "dropped" in actions


def test_section_minimums_preservation():
    """Verify section minimums ensure critical sections are kept even with lower scores."""
    high_score_general = ScoredItem(
        item=ExtractedItem(id="h1", item_type="entity", text="general entity item with high score", source_turn_indices=[0]),
        score=0.99,
    )
    lower_score_state = ScoredItem(
        item=ExtractedItem(id="s1", item_type="current_state", text="status: running in production", source_turn_indices=[1]),
        score=0.60,
    )
    items = [high_score_general, lower_score_state]

    res = compress_to_budget(items, budget=12, section_minimums={"current_state": 1})

    # The current_state item should be retained despite lower score
    types_kept = [i.item.item_type for i in res.items]
    assert "current_state" in types_kept
    assert res.total_tokens <= 12


def test_item_shortening():
    """Verify long items are shortened when enough partial budget remains."""
    long_text = "This is a very long text item with many words and sentences describing in extensive detail how the entire system pipeline operates across all stages."
    item = ScoredItem(
        item=ExtractedItem(id="long_1", item_type="goal", text=long_text, source_turn_indices=[0]),
        score=0.95,
    )
    res = compress_to_budget([item], budget=10)

    assert res.total_tokens <= 10
    assert len(res.items) == 1
    assert res.items[0].item.metadata.get("was_shortened") is True
    assert res.decisions[0].action == "shortened"
    assert "..." in res.items[0].item.text


def test_empty_and_zero_budget():
    """Verify zero budget and empty items."""
    assert compress_to_budget([], budget=100).items == []
    assert compress_to_budget([ScoredItem(item=ExtractedItem(id="1", item_type="goal", text="test", source_turn_indices=[0]), score=0.5)], budget=0).items == []
