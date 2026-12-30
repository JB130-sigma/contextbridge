"""Redundancy detection and deduplication module for ContextBridge.

Identifies repeating and overlapping items, groups them into redundancy
clusters with a designated representative, handles superseded decisions/states,
and maintains a full merge audit record.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set
from contextbridge.embeddings import BaseEmbedder, SyntheticEmbedder, cosine_similarity
from contextbridge.scorer import ScoredItem


@dataclass
class RedundancyCluster:
    """A cluster of overlapping items with one designated representative."""

    cluster_id: int
    representative: ScoredItem
    items: List[ScoredItem] = field(default_factory=list)
    merged_item_ids: List[str] = field(default_factory=list)
    superseded_records: List[str] = field(default_factory=list)


@dataclass
class DeduplicationResult:
    """The result of deduplication containing clusters, representatives, and merge log."""

    clusters: List[RedundancyCluster]
    deduplicated_items: List[ScoredItem]
    merge_log: List[Dict[str, Any]]


def _token_jaccard(s1: str, s2: str) -> float:
    """Fallback lexical similarity between two text strings."""
    tokens1 = set(s1.lower().split())
    tokens2 = set(s2.lower().split())
    if not tokens1 or not tokens2:
        return 0.0
    return len(tokens1 & tokens2) / len(tokens1 | tokens2)


def detect_redundancy(
    scored_items: List[ScoredItem],
    embedder: Optional[BaseEmbedder] = None,
    threshold: float = 0.80,
) -> DeduplicationResult:
    """Group duplicate/overlapping items into clusters and elect representatives.

    Args:
        scored_items: List of scored candidate items.
        embedder: Optional embedding model to compute semantic similarity.
        threshold: Cosine similarity threshold for clustering duplicates.

    Returns:
        DeduplicationResult containing clusters, deduplicated items, and merge audit.
    """
    if not scored_items:
        return DeduplicationResult(clusters=[], deduplicated_items=[], merge_log=[])

    emb = embedder or SyntheticEmbedder(dimension=32)
    texts = [s.item.text for s in scored_items]
    vectors = emb.embed(texts)

    visited: Set[int] = set()
    clusters: List[RedundancyCluster] = []
    merge_log: List[Dict[str, Any]] = []

    cluster_counter = 0

    for i, item_i in enumerate(scored_items):
        if i in visited:
            continue

        cluster_members = [item_i]
        visited.add(i)

        for j in range(i + 1, len(scored_items)):
            if j in visited:
                continue

            item_j = scored_items[j]

            # Only cluster if item types match or both are entities
            if item_i.item.item_type != item_j.item.item_type:
                continue

            # Compare vectors
            sim = cosine_similarity(vectors[i], vectors[j])
            # Check lexical overlap as additional safeguard for near-identical phrases
            jaccard = _token_jaccard(item_i.item.text, item_j.item.text)

            if sim >= threshold or jaccard >= 0.70:
                cluster_members.append(item_j)
                visited.add(j)

        # Pick representative: item with highest score, tie-break by latest turn
        def rep_sort_key(s: ScoredItem):
            latest_turn = max(s.item.source_turn_indices) if s.item.source_turn_indices else -1
            return (s.score, latest_turn)

        cluster_members.sort(key=rep_sort_key, reverse=True)
        representative = cluster_members[0]

        # Consolidate turn indices
        all_turns = set(representative.item.source_turn_indices)
        merged_ids: List[str] = []
        superseded: List[str] = []

        rep_max_turn = max(representative.item.source_turn_indices) if representative.item.source_turn_indices else 0

        for m in cluster_members[1:]:
            merged_ids.append(m.item.id)
            all_turns.update(m.item.source_turn_indices)

            m_max_turn = max(m.item.source_turn_indices) if m.item.source_turn_indices else 0
            # If representative comes from a later turn and alters decision/state
            if rep_max_turn > m_max_turn and m.item.item_type in {"decision", "current_state", "next_action"}:
                superseded.append(
                    f"Turn {m_max_turn} '{m.item.text}' superseded by Turn {rep_max_turn} '{representative.item.text}'"
                )

        representative.item.source_turn_indices = sorted(all_turns)
        if superseded:
            representative.item.metadata["superseded_notes"] = superseded

        cluster = RedundancyCluster(
            cluster_id=cluster_counter,
            representative=representative,
            items=cluster_members,
            merged_item_ids=merged_ids,
            superseded_records=superseded,
        )
        clusters.append(cluster)

        merge_log.append({
            "cluster_id": cluster_counter,
            "representative_id": representative.item.id,
            "item_type": representative.item.item_type,
            "merged_count": len(cluster_members),
            "merged_item_ids": merged_ids,
            "superseded": superseded,
        })

        cluster_counter += 1

    deduplicated_items = [c.representative for c in clusters]
    # Sort deduplicated items by importance score
    deduplicated_items.sort(key=lambda s: s.score, reverse=True)

    return DeduplicationResult(
        clusters=clusters,
        deduplicated_items=deduplicated_items,
        merge_log=merge_log,
    )
