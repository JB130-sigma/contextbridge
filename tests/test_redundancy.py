"""Tests for Stage 7 Redundancy Detection."""

from contextbridge.embeddings import SyntheticEmbedder
from contextbridge.extractor import ExtractedItem
from contextbridge.redundancy import RedundancyCluster, detect_redundancy
from contextbridge.scorer import ScoredItem


def test_detect_redundancy_duplicate_clustering():
    """Verify identical/near-identical items are grouped into a cluster."""
    item1 = ScoredItem(
        item=ExtractedItem(id="1", item_type="requirement", text="must use python 3.11", source_turn_indices=[0]),
        score=0.75,
    )
    item2 = ScoredItem(
        item=ExtractedItem(id="2", item_type="requirement", text="must use python 3.11", source_turn_indices=[3]),
        score=0.85,
    )
    other = ScoredItem(
        item=ExtractedItem(id="3", item_type="requirement", text="enforce strict typing", source_turn_indices=[2]),
        score=0.70,
    )

    result = detect_redundancy([item1, item2, other])

    assert len(result.clusters) == 2
    assert len(result.deduplicated_items) == 2

    # Verify cluster has 2 items and merged turn indices [0, 3]
    dup_cluster = next(c for c in result.clusters if len(c.items) == 2)
    assert dup_cluster.representative.item.id == "2"  # higher score
    assert dup_cluster.representative.item.source_turn_indices == [0, 3]
    assert "1" in dup_cluster.merged_item_ids


def test_superseded_decision_handling():
    """Verify earlier superseded decision is recorded in superseded_records."""
    early_decision = ScoredItem(
        item=ExtractedItem(id="d1", item_type="decision", text="decided to use sqlite", source_turn_indices=[1]),
        score=0.80,
    )
    revised_decision = ScoredItem(
        item=ExtractedItem(id="d2", item_type="decision", text="decided to use postgresql instead of sqlite", source_turn_indices=[6]),
        score=0.92,
    )

    # Embedder with high overlap on database decision
    result = detect_redundancy([early_decision, revised_decision], threshold=0.60)

    # Should cluster and note superseded
    assert len(result.clusters) == 1
    cluster = result.clusters[0]
    assert cluster.representative.item.id == "d2"
    assert len(cluster.superseded_records) > 0
    assert "superseded by" in cluster.superseded_records[0]


def test_empty_redundancy_input():
    """Verify empty input returns empty results."""
    res = detect_redundancy([])
    assert res.clusters == []
    assert res.deduplicated_items == []
    assert res.merge_log == []
