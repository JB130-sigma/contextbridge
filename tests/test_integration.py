"""End-to-end integration tests for the full ContextBridge system."""

import pytest
from contextbridge.continuation import ContinuationHarness, ContinuationTask
from contextbridge.evaluator import ReferenceItem, get_sample_evaluation_dataset
from contextbridge.parser import parse_transcript
from contextbridge.pipeline import run_pipeline


def test_full_pipeline_integration():
    """Verify complete pipeline execution from raw text to evaluation and downstream continuation."""
    dataset = get_sample_evaluation_dataset()
    transcript = "\n\n".join(f"{t.role.capitalize()}: {t.text}" for t in dataset.turns)
    parsed_turns = parse_transcript(transcript)

    budget = 150
    result = run_pipeline(
        turns=parsed_turns,
        budget=budget,
        references=dataset.references,
    )

    # 1. Verify context pack output
    assert "context_pack" in result
    assert "context_pack_markdown" in result
    meta = result["context_pack"]["metadata"]
    assert meta["token_count"] <= budget
    assert meta["token_budget"] == budget
    assert meta["compression_ratio"] < 1.0

    # 2. Verify typed sections exist
    sections = result["context_pack"]["sections"]
    assert any(k in sections for k in ["current_state", "decision", "next_action", "goal"])

    # 3. Verify baselines
    baselines = result["baselines"]
    assert "extractive" in baselines
    assert "llm_summary" in baselines
    assert baselines["extractive"]["token_count"] <= budget
    assert baselines["llm_summary"]["token_count"] <= budget

    # 4. Verify evaluation metrics
    evaluation = result["evaluation"]
    assert "contextbridge" in evaluation
    assert "extractive" in evaluation
    assert "llm_summary" in evaluation

    cb_eval = evaluation["contextbridge"]
    assert "overall_retention" in cb_eval
    assert cb_eval["overall_retention"] >= 0.5  # ContextBridge retains critical items

    # 5. Verify downstream task continuation
    harness = ContinuationHarness()
    task = ContinuationTask(
        task_id="e2e_continuation",
        instruction="What is the next step to execute?",
        expected_criteria=["implement PBKDF2 password upgrade"],
    )
    cont_res = harness.run_test(
        compressed_context=result["context_pack_markdown"],
        task=task,
        method_name="contextbridge",
    )
    assert cont_res.success is True
    assert "implement PBKDF2 password upgrade" in cont_res.response


def test_pipeline_on_edge_cases():
    """Verify pipeline stability on tiny and single-turn inputs."""
    short_turns = parse_transcript("User: Let's use SQLite.\nAssistant: Configured SQLite.")
    result = run_pipeline(turns=short_turns, budget=50)

    assert result["context_pack"]["metadata"]["token_count"] <= 50
    assert len(result["segments"]) >= 1
