"""Tests for Stage 12 Downstream LLM Continuation Test."""

from contextbridge.continuation import (
    ContinuationHarness,
    ContinuationResult,
    ContinuationTask,
)


def test_build_prompt():
    """Verify prompt formatting combines context and continuation instruction."""
    harness = ContinuationHarness()
    prompt = harness.build_prompt(
        compressed_context="Decided: Use FastAPI.",
        instruction="What framework should we use?",
    )
    assert "--- BEGIN CONTEXT ---" in prompt
    assert "Decided: Use FastAPI." in prompt
    assert "Instruction: What framework should we use?" in prompt


def test_run_continuation_test_scoring():
    """Verify scoring based on satisfied criteria."""
    task = ContinuationTask(
        task_id="task_1",
        instruction="State the immediate next action and constraint.",
        expected_criteria=[
            "migrate database schema",
            "zero downtime required",
        ],
    )
    mock_llm = lambda p: "We must migrate database schema while zero downtime required is respected."

    harness = ContinuationHarness(llm_fn=mock_llm)
    res = harness.run_test(
        compressed_context="Some context",
        task=task,
        method_name="test_method",
    )

    assert res.method_name == "test_method"
    assert res.score == 1.0
    assert res.success is True
    assert res.criteria_results["migrate database schema"] is True
    assert res.criteria_results["zero downtime required"] is True
    assert len(res.response) > 0


def test_compare_methods():
    """Verify comparing multiple methods with responses saved."""
    task = ContinuationTask(
        task_id="auth_task",
        instruction="What is next step?",
        expected_criteria=["implement PBKDF2 password upgrade"],
    )

    outputs = {
        "contextbridge": "## Next Actions\n- implement PBKDF2 password upgrade",
        "extractive": "The team talked about various things.",
    }

    harness = ContinuationHarness()
    results = harness.compare_methods(outputs, task)

    assert "contextbridge" in results
    assert "extractive" in results
    assert results["contextbridge"].success is True
    assert results["extractive"].success is False
    assert len(results["contextbridge"].response) > 0
    assert len(results["extractive"].response) > 0
