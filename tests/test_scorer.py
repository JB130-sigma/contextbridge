"""Tests for Stage 6 Importance Scoring."""

from contextbridge.config import ScoringConfig
from contextbridge.extractor import ExtractedItem
from contextbridge.scorer import score_item, score_items


def test_score_item_factors_and_explanation():
    """Verify that scoring is explainable with detailed factors and explanation."""
    item = ExtractedItem(
        id="item_1",
        item_type="current_state",
        text="Status: server running on port 8080",
        source_turn_indices=[4],
    )
    scored = score_item(item, total_turns=5, frequency=1)

    assert scored.score > 0.0
    assert "type_priority" in scored.factors
    assert "recency" in scored.factors
    assert "frequency" in scored.factors
    assert scored.factors["recency"] == 1.0
    assert "current_state" in scored.explanation


def test_recency_effect():
    """Verify that a later mention yields higher recency and overall score."""
    early_item = ExtractedItem(
        id="i1",
        item_type="decision",
        text="Use PostgreSQL",
        source_turn_indices=[0],
    )
    late_item = ExtractedItem(
        id="i2",
        item_type="decision",
        text="Use SQLite",
        source_turn_indices=[9],
    )
    cfg = ScoringConfig(type_weight=0.4, recency_weight=0.4, frequency_weight=0.2)
    s_early = score_item(early_item, total_turns=10, config=cfg)
    s_late = score_item(late_item, total_turns=10, config=cfg)

    assert s_late.score > s_early.score
    assert s_late.factors["recency"] > s_early.factors["recency"]


def test_type_priority_effect():
    """Verify that critical types (e.g. current_state) outrank entities at same turn."""
    state_item = ExtractedItem(
        id="i_state",
        item_type="current_state",
        text="State: ready for testing",
        source_turn_indices=[2],
    )
    entity_item = ExtractedItem(
        id="i_ent",
        item_type="entity",
        text="test_module",
        source_turn_indices=[2],
    )
    s_state = score_item(state_item, total_turns=5)
    s_entity = score_item(entity_item, total_turns=5)

    assert s_state.score > s_entity.score


def test_score_items_sorting_and_empty():
    """Verify batch scoring sorts items in descending order."""
    assert score_items([], total_turns=5) == []

    items = [
        ExtractedItem(id="1", item_type="entity", text="alpha", source_turn_indices=[0]),
        ExtractedItem(id="2", item_type="next_action", text="deploy to prod", source_turn_indices=[5]),
        ExtractedItem(id="3", item_type="goal", text="build app", source_turn_indices=[1]),
    ]
    scored_list = score_items(items, total_turns=6)
    assert len(scored_list) == 3
    assert scored_list[0].score >= scored_list[1].score >= scored_list[2].score
    assert scored_list[0].item.item_type == "next_action"
