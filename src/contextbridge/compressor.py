"""Token-budget compression module for ContextBridge.

Selects, prioritizes, and condenses deduplicated items to strictly fit within
a fixed token budget while respecting section minimums and producing an explainable
keep/shorten/drop log.
"""

from copy import deepcopy
from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional
from contextbridge.scorer import ScoredItem

TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]")


def count_tokens(text: str) -> int:
    """Estimate token count of a given text string."""
    if not text:
        return 0
    return len(TOKEN_PATTERN.findall(text))


def _shorten_text_to_tokens(text: str, target_tokens: int) -> str:
    """Shorten text to fit within target_tokens, appending an ellipsis."""
    tokens = TOKEN_PATTERN.findall(text)
    if len(tokens) <= target_tokens:
        return text
    ellipsis_toks = count_tokens("...")
    max_body = max(target_tokens - ellipsis_toks, 1)
    shortened = " ".join(tokens[:max_body]) + "..."
    while count_tokens(shortened) > target_tokens and max_body > 1:
        max_body -= 1
        shortened = " ".join(tokens[:max_body]) + "..."
    return shortened


@dataclass
class CompressionDecision:
    """An explainable log entry for an item compression choice."""

    item_id: str
    action: str  # "kept", "shortened", "dropped"
    item_type: str
    original_tokens: int
    final_tokens: int
    reason: str


@dataclass
class CompressedContext:
    """Result of token-budget compression with selected items and audit log."""

    items: List[ScoredItem]
    total_tokens: int
    token_budget: int
    decisions: List[CompressionDecision] = field(default_factory=list)


def compress_to_budget(
    items: List[ScoredItem],
    budget: int = 1000,
    section_minimums: Optional[Dict[str, int]] = None,
) -> CompressedContext:
    """Select and condense items to fit strictly within the token budget.

    Guarantees that total tokens of returned items <= budget.
    """
    if budget <= 0 or not items:
        return CompressedContext(items=[], total_tokens=0, token_budget=budget, decisions=[])

    sec_mins = dict(section_minimums or {"current_state": 1, "constraint": 1, "next_action": 1})
    remaining_budget = budget
    selected_items: List[ScoredItem] = []
    decisions: List[CompressionDecision] = []
    selected_ids = set()

    # Sort candidates by score descending
    candidates = sorted(items, key=lambda s: s.score, reverse=True)

    # Pass 1: Satisfy section minimums
    for sec_type, min_count in sec_mins.items():
        count_fulfilled = 0
        matching = [c for c in candidates if c.item.item_type == sec_type and c.item.id not in selected_ids]
        for candidate in matching:
            if count_fulfilled >= min_count or remaining_budget <= 0:
                break
            tok_count = count_tokens(candidate.item.text)
            if tok_count <= remaining_budget:
                selected_items.append(deepcopy(candidate))
                selected_ids.add(candidate.item.id)
                remaining_budget -= tok_count
                count_fulfilled += 1
                decisions.append(
                    CompressionDecision(
                        item_id=candidate.item.id,
                        action="kept",
                        item_type=candidate.item.item_type,
                        original_tokens=tok_count,
                        final_tokens=tok_count,
                        reason=f"Selected for section minimum '{sec_type}'",
                    )
                )

    # Pass 2: Fill remaining budget with highest-scoring candidates
    for candidate in candidates:
        if candidate.item.id in selected_ids:
            continue

        if remaining_budget <= 0:
            decisions.append(
                CompressionDecision(
                    item_id=candidate.item.id,
                    action="dropped",
                    item_type=candidate.item.item_type,
                    original_tokens=count_tokens(candidate.item.text),
                    final_tokens=0,
                    reason="Budget exhausted",
                )
            )
            continue

        tok_count = count_tokens(candidate.item.text)
        if tok_count <= remaining_budget:
            selected_items.append(deepcopy(candidate))
            selected_ids.add(candidate.item.id)
            remaining_budget -= tok_count
            decisions.append(
                CompressionDecision(
                    item_id=candidate.item.id,
                    action="kept",
                    item_type=candidate.item.item_type,
                    original_tokens=tok_count,
                    final_tokens=tok_count,
                    reason=f"Fits within budget (score: {candidate.score:.2f})",
                )
            )
        elif remaining_budget >= 8:
            # Shorten if there's enough space for a meaningful summary fragment
            shortened_item = deepcopy(candidate)
            shortened_text = _shorten_text_to_tokens(shortened_item.item.text, remaining_budget)
            final_toks = count_tokens(shortened_text)
            if final_toks <= remaining_budget:
                shortened_item.item.text = shortened_text
                shortened_item.item.metadata["was_shortened"] = True
                selected_items.append(shortened_item)
                selected_ids.add(candidate.item.id)
                remaining_budget -= final_toks
                decisions.append(
                    CompressionDecision(
                        item_id=candidate.item.id,
                        action="shortened",
                        item_type=candidate.item.item_type,
                        original_tokens=tok_count,
                        final_tokens=final_toks,
                        reason=f"Shortened to fit remaining budget ({final_toks}/{tok_count} toks)",
                    )
                )
            else:
                decisions.append(
                    CompressionDecision(
                        item_id=candidate.item.id,
                        action="dropped",
                        item_type=candidate.item.item_type,
                        original_tokens=tok_count,
                        final_tokens=0,
                        reason=f"Exceeds remaining budget ({tok_count} > {remaining_budget})",
                    )
                )
        else:
            decisions.append(
                CompressionDecision(
                    item_id=candidate.item.id,
                    action="dropped",
                    item_type=candidate.item.item_type,
                    original_tokens=tok_count,
                    final_tokens=0,
                    reason=f"Exceeds remaining budget ({tok_count} > {remaining_budget})",
                )
            )

    total_tokens = sum(count_tokens(item.item.text) for item in selected_items)
    # Invariant assertion check
    assert total_tokens <= budget, f"Compressed tokens {total_tokens} exceeded budget {budget}"

    return CompressedContext(
        items=selected_items,
        total_tokens=total_tokens,
        token_budget=budget,
        decisions=decisions,
    )
