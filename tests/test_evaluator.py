"""Tests for Stage 11 Evaluation Framework."""

from contextbridge.baselines import BaselineResult
from contextbridge.evaluator import (
    EvaluationDataset,
    EvaluationResult,
    ReferenceItem,
    evaluate_comparison,
    evaluate_output,
    get_sample_evaluation_dataset,
)
from contextbridge.generator import ContextPack


def test_evaluate_output_categories():
    """Verify retention scoring across all 5 key task categories."""
    output_text = (
        "## Technical Decisions\n"
        "- [Turn 1] Decided to use PostgreSQL for data storage.\n"
        "## Constraints\n"
        "- [Turn 2] Must not exceed 100ms response latency.\n"
        "## Key Entities\n"
        "- RedisCache"
    )

    references = [
        ReferenceItem(category="decision", text="use PostgreSQL for data storage", keywords=["PostgreSQL", "storage"]),
        ReferenceItem(category="constraint", text="must not exceed 100ms response latency", keywords=["100ms", "latency"]),
        ReferenceItem(category="entity", text="RedisCache", keywords=["RedisCache"]),
        ReferenceItem(category="task_state", text="schema migration finished", keywords=["schema", "migration", "finished"]),
        ReferenceItem(category="open_issue", text="connection pool timeout error", keywords=["connection", "timeout"]),
    ]

    res = evaluate_output(
        output_text=output_text,
        references=references,
        token_count=30,
        original_token_count=150,
        method_name="test_method",
    )

    assert res.method_name == "test_method"
    assert res.compression_ratio == 0.2
    assert res.decision_retention == 1.0
    assert res.constraint_retention == 1.0
    assert res.entity_retention == 1.0
    assert res.task_state_retention == 0.0
    assert res.open_issue_retention == 0.0
    assert res.overall_retention == 0.6  # 3 of 5 retained


def test_evaluate_comparison():
    """Verify comparison evaluation across multiple methods."""
    refs = [
        ReferenceItem(category="decision", text="Use SQLite", keywords=["SQLite"]),
    ]
    pack = ContextPack(
        markdown="Decided: Use SQLite for storage.",
        data={},
        token_count=10,
        token_budget=50,
        original_tokens=100,
        compression_ratio=0.1,
    )
    baselines = {
        "extractive": BaselineResult(
            method_name="extractive",
            text="General overview without specific database name.",
            token_count=10,
            token_budget=50,
        ),
    }

    comparison = evaluate_comparison(
        context_pack=pack,
        baselines=baselines,
        references=refs,
        original_token_count=100,
    )

    assert "contextbridge" in comparison
    assert "extractive" in comparison
    assert comparison["contextbridge"].decision_retention == 1.0
    assert comparison["extractive"].decision_retention == 0.0


def test_get_sample_evaluation_dataset():
    """Verify built-in annotated benchmark dataset integrity."""
    dataset = get_sample_evaluation_dataset()
    assert dataset.dataset_id == "auth_migration_task"
    assert len(dataset.turns) >= 5
    assert len(dataset.references) == 5

    categories = {r.category for r in dataset.references}
    assert categories == {"entity", "decision", "constraint", "task_state", "open_issue"}
