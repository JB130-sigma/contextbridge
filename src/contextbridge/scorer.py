"""Importance scoring module for ContextBridge.

Estimates how necessary each extracted item is for task continuation using
explainable factors including item type, recency, and mention frequency.
"""

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from contextbridge.config import ScoringConfig
from contextbridge.extractor import ExtractedItem

DEFAULT_TYPE_PRIORITIES: Dict[str, float] = {
    "current_state": 1.0,
    "state": 1.0,
    "open_task": 0.95,
    "next_action": 0.95,
    "unresolved_issue": 0.95,
    "constraint": 0.90,
    "fact": 0.90,
    "decision": 0.85,
    "goal": 0.85,
    "requirement": 0.80,
    "artifact": 0.75,
    "completed_task": 0.70,
    "dependency": 0.70,
    "entity": 0.60,
}


@dataclass
class ScoredItem:
    """An extracted item annotated with an explainable importance score."""

    item: ExtractedItem
    score: float
    factors: Dict[str, float] = field(default_factory=dict)
    explanation: str = ""


def score_item(
    item: ExtractedItem,
    total_turns: int,
    frequency: int = 1,
    config: Optional[ScoringConfig] = None,
) -> ScoredItem:
    """Calculate an explainable importance score for an extracted item."""
    cfg = config or ScoringConfig()

    # 1. Type factor
    type_priority = DEFAULT_TYPE_PRIORITIES.get(item.item_type, 0.5)

    # 2. Recency factor (normalized position of latest turn mention)
    if total_turns > 1 and item.source_turn_indices:
        latest_turn = max(item.source_turn_indices)
        recency = latest_turn / (total_turns - 1)
    else:
        recency = 1.0

    # 3. Frequency factor (log-scaled or capped mention count)
    freq_score = min(frequency / 5.0, 1.0)

    # Weighted sum
    total_weight = cfg.type_weight + cfg.recency_weight + cfg.frequency_weight
    if total_weight <= 0:
        total_weight = 1.0

    raw_score = (
        (type_priority * cfg.type_weight)
        + (recency * cfg.recency_weight)
        + (freq_score * cfg.frequency_weight)
    ) / total_weight

    score = round(raw_score, 4)

    factors = {
        "type_priority": round(type_priority, 4),
        "recency": round(recency, 4),
        "frequency": round(freq_score, 4),
    }

    explanation = (
        f"type={item.item_type} (p={type_priority:.2f}), "
        f"recency={recency:.2f}, freq={frequency} -> score={score:.4f}"
    )

    return ScoredItem(
        item=item,
        score=score,
        factors=factors,
        explanation=explanation,
    )


def score_items(
    items: List[ExtractedItem],
    total_turns: int,
    config: Optional[ScoringConfig] = None,
) -> List[ScoredItem]:
    """Score a collection of extracted items, tracking mention frequencies across items."""
    if not items:
        return []

    # Count textual repetition across items as proxy for mention frequency
    text_counts = Counter(item.text.lower().strip() for item in items)

    scored: List[ScoredItem] = []
    for itm in items:
        freq = text_counts[itm.text.lower().strip()]
        scored.append(score_item(itm, total_turns=total_turns, frequency=freq, config=config))

    # Sort descending by importance score
    scored.sort(key=lambda s: s.score, reverse=True)
    return scored
