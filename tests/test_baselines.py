"""Tests for Stage 10 Baseline Implementations."""

from contextbridge.baselines import (
    BaselineResult,
    ExtractiveBaseline,
    LLMSummarizationBaseline,
    run_baselines,
)
from contextbridge.parser import Turn


def _sample_conversation():
    return [
        Turn(index=0, role="user", text="We need to build a distributed cache. Must use Redis."),
        Turn(index=1, role="assistant", text="Understood. We will configure Redis with Sentinel for high availability."),
        Turn(index=2, role="user", text="Also require cluster mode enabled and 500ms max latency."),
        Turn(index=3, role="assistant", text="Configured cluster mode with sharding across three nodes."),
    ]


def test_extractive_baseline_budget():
    """Verify extractive baseline produces coherent output within token budget."""
    turns = _sample_conversation()
    budget = 18

    baseline = ExtractiveBaseline()
    res = baseline.compress(turns, budget=budget)

    assert res.method_name == "extractive"
    assert res.token_count <= budget
    assert len(res.text) > 0
    assert res.metadata["selected_sentences"] > 0


def test_llm_summarization_baseline_budget():
    """Verify LLM summary baseline generates summary constrained to budget."""
    turns = _sample_conversation()
    budget = 15

    baseline = LLMSummarizationBaseline()
    res = baseline.compress(turns, budget=budget)

    assert res.method_name == "llm_summary"
    assert res.token_count <= budget
    assert len(res.text) > 0


def test_custom_llm_summarization():
    """Verify pluggable LLM function support in summarizer."""
    turns = _sample_conversation()
    mock_llm = lambda transcript: "Custom summary: Redis cache architecture was successfully decided and configured."

    baseline = LLMSummarizationBaseline(llm_fn=mock_llm)
    res = baseline.compress(turns, budget=20)

    assert res.method_name == "llm_summary"
    assert "Custom summary" in res.text
    assert res.token_count <= 20


def test_run_baselines_suite():
    """Verify run_baselines executes both methods with identical budgets."""
    turns = _sample_conversation()
    budget = 25
    results = run_baselines(turns, budget=budget)

    assert "extractive" in results
    assert "llm_summary" in results
    assert results["extractive"].token_count <= budget
    assert results["llm_summary"].token_count <= budget


def test_empty_turns_baselines():
    """Verify handling of empty conversation inputs."""
    res_ext = ExtractiveBaseline().compress([], budget=50)
    assert res_ext.token_count == 0
    assert res_ext.text == ""

    res_llm = LLMSummarizationBaseline().compress([], budget=50)
    assert res_llm.token_count == 0
    assert res_llm.text == ""
