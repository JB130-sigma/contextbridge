"""Tests for Stage 5 Information Extraction."""

from contextbridge.extractor import (
    ITEM_TYPES,
    ExtractedItem,
    extract_items_from_segments,
    extract_items_from_turns,
)
from contextbridge.parser import Turn
from contextbridge.preprocessor import preprocess_turns
from contextbridge.segmenter import TopicSegment


def test_extract_items_from_turns():
    """Verify typed items extraction from conversation sentences."""
    raw_turns = [
        Turn(
            index=0,
            role="user",
            text="Our goal is to build an auth proxy. We must have rate limiting. Constraint: budget must not exceed 500 tokens.",
        ),
        Turn(
            index=1,
            role="assistant",
            text="We decided to use Redis for token bucket rate limiting. Implemented: basic proxy endpoint. Issue: memory leak in stream handler.",
        ),
        Turn(
            index=2,
            role="user",
            text="Next step: resolve the memory leak and test in staging. Depends on Redis cluster setup.",
        ),
    ]
    prepped = preprocess_turns(raw_turns)
    items = extract_items_from_turns(prepped)

    types_found = {item.item_type for item in items}
    assert "goal" in types_found
    assert "requirement" in types_found
    assert "constraint" in types_found
    assert "decision" in types_found
    assert "completed_task" in types_found
    assert "unresolved_issue" in types_found
    assert "next_action" in types_found
    assert "dependency" in types_found

    # Verify source turns link
    for itm in items:
        assert len(itm.source_turn_indices) > 0
        assert itm.item_type in ITEM_TYPES


def test_entity_extraction_from_protected_spans():
    """Verify entities extracted from code identifiers and paths."""
    turn = Turn(
        index=3,
        role="assistant",
        text="Check `UserSessionHandler` defined in `src/auth/session.py`.",
    )
    prepped = preprocess_turns([turn])
    items = extract_items_from_turns(prepped)

    entities = [i for i in items if i.item_type == "entity"]
    entity_texts = [e.text for e in entities]

    assert "UserSessionHandler" in entity_texts
    assert "src/auth/session.py" in entity_texts


def test_extract_items_from_segments():
    """Verify extraction preserving segment_id attribution."""
    turns1 = preprocess_turns([Turn(index=0, role="user", text="Goal: build database engine.")])
    turns2 = preprocess_turns([Turn(index=1, role="user", text="Bug: connection refused on port 5432.")])

    seg1 = TopicSegment(segment_id=0, start_turn=0, end_turn=0, turns=turns1, label="Db")
    seg2 = TopicSegment(segment_id=1, start_turn=1, end_turn=1, turns=turns2, label="Bug")

    items = extract_items_from_segments([seg1, seg2])
    assert len(items) >= 2
    assert any(i.segment_id == 0 for i in items)
    assert any(i.segment_id == 1 for i in items)


def test_empty_turns():
    """Verify extraction on empty input."""
    assert extract_items_from_turns([]) == []
    assert extract_items_from_segments([]) == []
