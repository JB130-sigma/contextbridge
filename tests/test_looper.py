"""Tests for Milestone 4: Looping prompt converter and self-iteration protocol."""

from fastapi.testclient import TestClient
from contextbridge.api import app
from contextbridge.looper import (
    LoopConfig,
    convert_to_looping_prompt,
    _extract_objective,
    _extract_checklist_items,
)


def test_extract_objective_and_checklist():
    """Verify automatic objective extraction and actionable checklist derivation."""
    prompt = """
    Goal: Refactor PostgreSQL database schema.
    - Implement migration script using Alembic.
    - Add index on user_id and email columns.
    - Verify with unit tests.
    - Ensure zero downtime cutover.
    """
    obj = _extract_objective(prompt)
    assert "Refactor PostgreSQL database schema" in obj

    checklist = _extract_checklist_items(prompt)
    assert len(checklist) >= 4
    assert any("Alembic" in item for item in checklist)
    assert any("index" in item.lower() for item in checklist)
    assert any("zero downtime" in item.lower() for item in checklist)


def test_protocol_structure_detailed_vs_concise():
    """Verify that both detailed and concise styles contain the complete 5-stage loop protocol."""
    prompt = "Create a FastAPI authentication microservice with JWT and rate limiting."

    # Detailed style
    res_detailed = convert_to_looping_prompt(prompt, LoopConfig(max_iterations=7, style="detailed"))
    md_det = res_detailed.markdown
    assert "AUTONOMOUS TASK LOOP" in md_det
    assert "PRIMARY OBJECTIVE" in md_det
    assert "SUCCESS CRITERIA CHECKLIST" in md_det
    assert "PHASED STEP PLAN" in md_det
    assert "EXECUTION PROTOCOL (Plan -> Execute -> Verify -> Log -> Decide)" in md_det
    assert "SELF-CRITIQUE RUBRIC" in md_det
    assert "STOP CONDITIONS" in md_det
    assert "ITERATION LOG" in md_det
    assert "7" in md_det  # Iteration cap

    # Concise style
    res_concise = convert_to_looping_prompt(prompt, LoopConfig(max_iterations=3, style="concise"))
    md_con = res_concise.markdown
    assert "PROTOCOL: PLAN -> EXECUTE -> VERIFY -> LOG -> DECIDE" in md_con
    assert "ask the user" in md_con.lower()
    # Concise should be significantly shorter than detailed
    assert len(md_con) < len(md_det)


def test_strictness_policies_and_human_escalation():
    """Verify that strictness levels tailor verification and enforce 'ask user when blocked'."""
    prompt = "Fix database transaction leak."

    # Strict mode
    strict_res = convert_to_looping_prompt(prompt, LoopConfig(strictness="strict"))
    assert "Strict Verification Required" in strict_res.markdown
    assert "Never mark an item done based on assumption" in strict_res.markdown
    assert "Zero Guesswork" in strict_res.markdown

    # Permissive mode
    perm_res = convert_to_looping_prompt(prompt, LoopConfig(strictness="permissive"))
    assert "Permissive Iteration" in perm_res.markdown

    # All modes must enforce asking the user when blocked
    assert "ask the user" in strict_res.markdown.lower()
    assert "ask the user" in perm_res.markdown.lower()


def test_api_loop_endpoint():
    """Verify the POST /api/loop endpoint returns structured prompt and metadata."""
    client = TestClient(app)
    payload = {
        "task_prompt": "Build an ETL data pipeline in Python with automated tests.",
        "max_iterations": 4,
        "strictness": "strict",
        "style": "detailed",
    }
    response = client.post("/api/loop", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "markdown" in data
    assert "objective" in data
    assert "checklist" in data
    assert "step_plan" in data
    assert data["max_iterations"] == 4
    assert data["strictness"] == "strict"
    assert "Plan -> Execute -> Verify -> Log -> Decide" in data["markdown"]
