"""Evaluation framework module for ContextBridge.

Measures task-critical information retention and compression ratios across methods
(ContextBridge, Extractive Baseline, LLM Summarization Baseline) against
reference ground-truth annotations for entities, decisions, constraints,
task-states, and open-issues.
"""

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional
from contextbridge.baselines import BaselineResult
from contextbridge.compressor import count_tokens
from contextbridge.generator import ContextPack
from contextbridge.parser import Turn


@dataclass
class ReferenceItem:
    """A ground-truth piece of critical task information to evaluate retention for."""

    category: str  # "entity", "decision", "constraint", "task_state", "open_issue"
    text: str
    keywords: List[str] = field(default_factory=list)


@dataclass
class EvaluationDataset:
    """An annotated conversation dataset with ground-truth references."""

    dataset_id: str
    turns: List[Turn]
    references: List[ReferenceItem]


@dataclass
class EvaluationResult:
    """Retention metric scores and compression ratio for a single method."""

    method_name: str
    token_count: int
    compression_ratio: float
    entity_retention: float
    decision_retention: float
    constraint_retention: float
    task_state_retention: float
    open_issue_retention: float
    overall_retention: float
    category_scores: Dict[str, float] = field(default_factory=dict)
    matched_references: List[str] = field(default_factory=list)
    missing_references: List[str] = field(default_factory=list)


def _check_item_retention(ref: ReferenceItem, text: str) -> bool:
    """Determine whether a reference item is preserved in the output text."""
    lower_text = text.lower()

    # 1. Exact or near-exact phrase match
    clean_ref = ref.text.lower().strip()
    if clean_ref in lower_text:
        return True

    # 2. Check keywords: if all keywords are present (or >= 80% if >2 keywords)
    if ref.keywords:
        kw_matches = sum(1 for kw in ref.keywords if re.search(r"\b" + re.escape(kw.lower()) + r"\b", lower_text))
        if kw_matches == len(ref.keywords) or (len(ref.keywords) >= 3 and (kw_matches / len(ref.keywords)) >= 0.75):
            return True

    # 3. Substring word matching
    ref_words = [w for w in re.findall(r"\b[a-zA-Z0-9_\-]{3,}\b", clean_ref)]
    if ref_words:
        word_matches = sum(1 for w in ref_words if w in lower_text)
        if (word_matches / len(ref_words)) >= 0.75:
            return True

    return False


def evaluate_output(
    output_text: str,
    references: List[ReferenceItem],
    token_count: int,
    original_token_count: int,
    method_name: str = "method",
) -> EvaluationResult:
    """Evaluate retention of reference items within output text."""
    if not references:
        ratio = round(token_count / max(original_token_count, 1), 4)
        return EvaluationResult(
            method_name=method_name,
            token_count=token_count,
            compression_ratio=ratio,
            entity_retention=1.0,
            decision_retention=1.0,
            constraint_retention=1.0,
            task_state_retention=1.0,
            open_issue_retention=1.0,
            overall_retention=1.0,
        )

    categories = ["entity", "decision", "constraint", "task_state", "open_issue"]
    cat_totals: Dict[str, int] = {cat: 0 for cat in categories}
    cat_hits: Dict[str, int] = {cat: 0 for cat in categories}

    matched: List[str] = []
    missing: List[str] = []

    for ref in references:
        cat = ref.category
        if cat not in cat_totals:
            cat_totals[cat] = 0
            cat_hits[cat] = 0

        cat_totals[cat] += 1
        is_retained = _check_item_retention(ref, output_text)
        if is_retained:
            cat_hits[cat] += 1
            matched.append(f"[{cat}] {ref.text}")
        else:
            missing.append(f"[{cat}] {ref.text}")

    cat_scores: Dict[str, float] = {}
    for cat in categories:
        total = cat_totals.get(cat, 0)
        cat_scores[cat] = round(cat_hits.get(cat, 0) / total, 4) if total > 0 else 1.0

    total_refs = len(references)
    overall_retention = round(len(matched) / total_refs, 4) if total_refs > 0 else 1.0
    compression_ratio = round(token_count / max(original_token_count, 1), 4)

    return EvaluationResult(
        method_name=method_name,
        token_count=token_count,
        compression_ratio=compression_ratio,
        entity_retention=cat_scores.get("entity", 1.0),
        decision_retention=cat_scores.get("decision", 1.0),
        constraint_retention=cat_scores.get("constraint", 1.0),
        task_state_retention=cat_scores.get("task_state", 1.0),
        open_issue_retention=cat_scores.get("open_issue", 1.0),
        overall_retention=overall_retention,
        category_scores=cat_scores,
        matched_references=matched,
        missing_references=missing,
    )


def evaluate_comparison(
    context_pack: ContextPack,
    baselines: Dict[str, BaselineResult],
    references: List[ReferenceItem],
    original_token_count: int,
) -> Dict[str, EvaluationResult]:
    """Run evaluation across ContextBridge and all baselines."""
    results: Dict[str, EvaluationResult] = {}

    # 1. ContextBridge Context Pack
    results["contextbridge"] = evaluate_output(
        output_text=context_pack.to_markdown(),
        references=references,
        token_count=context_pack.token_count,
        original_token_count=original_token_count,
        method_name="contextbridge",
    )

    # 2. Baselines
    for b_name, b_res in baselines.items():
        results[b_name] = evaluate_output(
            output_text=b_res.text,
            references=references,
            token_count=b_res.token_count,
            original_token_count=original_token_count,
            method_name=b_name,
        )

    return results


def get_sample_evaluation_dataset() -> EvaluationDataset:
    """Return an annotated synthetic benchmark conversation dataset."""
    turns = [
        Turn(index=0, role="user", text="We are migrating the UserAuth system. Goal: migrate auth DB from MongoDB to PostgreSQL."),
        Turn(index=1, role="assistant", text="Understood. Decision: decided to use Alembic for PostgreSQL migrations."),
        Turn(index=2, role="user", text="Constraint: budget strictly requires zero database downtime during cutover."),
        Turn(index=3, role="assistant", text="Status: currently finished 30% of user schema migration. Issue: unhashed passwords discovered in legacy MongoDB collections."),
        Turn(index=4, role="user", text="Next step: implement PBKDF2 password upgrade script before running cutover. Entity: `auth_migration.py`."),
    ]

    references = [
        ReferenceItem(category="entity", text="auth_migration.py", keywords=["auth_migration.py"]),
        ReferenceItem(category="decision", text="use Alembic for migrations", keywords=["Alembic", "migrations"]),
        ReferenceItem(category="constraint", text="zero database downtime during cutover", keywords=["zero", "downtime", "cutover"]),
        ReferenceItem(category="task_state", text="finished 30% of user schema migration", keywords=["finished", "30%", "schema"]),
        ReferenceItem(category="open_issue", text="unhashed passwords discovered in legacy MongoDB", keywords=["unhashed", "passwords", "MongoDB"]),
    ]

    return EvaluationDataset(
        dataset_id="auth_migration_task",
        turns=turns,
        references=references,
    )
