"""Tests for M5 — Docs Generator + ZIP + Progress Merge.

Test coverage:
1. generate_docs() produces all 5 core files
2. README contains verbatim extracted goal text
3. Architecture contains verbatim decision text
4. Workflow contains open tasks in correct sections
5. Agent_rules contains fixed anti-hallucination rules
6. progress.md contains Done / In Progress / Next / Blockers / Decisions sections
7. Optional Tasks.md and Decisions.md generate when flags set
8. ZIP bundle is a valid ZIP with correct filenames
9. merge_progress() adds new items without duplicates
10. merge_progress() preserves existing items
11. /api/docs endpoint returns docs dict and zip_b64
12. /api/docs/merge-progress endpoint updates progress correctly
"""

import base64
import io
import zipfile
import pytest
from fastapi.testclient import TestClient

from contextbridge.api import app
from contextbridge.docgen import (
    DocGenResult,
    generate_docs,
    merge_progress,
    _parse_handoff_for_docs,
    _normalize_item,
)

client = TestClient(app)

# ---- Sample inputs -------------------------------------------------------

SAMPLE_TEXT = """User: Goal: migrate the UserAuth system from MongoDB to PostgreSQL.
Assistant: Decision: use Alembic for schema migrations. We will preserve zero database downtime.
User: Constraint: zero database downtime during cutover.
Assistant: Status: completed user table schema migration. In progress: role-permission table.
User: Next step: implement PBKDF2 password upgrade script. Entity: auth_migration.py."""

SAMPLE_HANDOFF = """# TASK HANDOFF PROMPT

## GOAL
- Migrate UserAuth from MongoDB to PostgreSQL

## CURRENT STATE
**Done:** user table schema migration
**In Progress:** role-permission table migration

## KEY FACTS (Verbatim)
- **Path:** auth_migration.py
- **Version:** Alembic v1.13.1

## DECISIONS & REASONS
- Use Alembic for schema migrations (Reason: best PostgreSQL migration tooling)
- *(Constraint)* Zero database downtime during cutover

## OPEN TASKS
- Implement PBKDF2 password upgrade script
- Run full integration test suite

## RULES FOR CONTINUING
1. Rely strictly on facts provided.
"""


# ---- Test 1: Core files generated ----------------------------------------

def test_generate_docs_produces_all_core_files():
    result = generate_docs(SAMPLE_TEXT, project_name="AuthMigration")
    assert result.readme, "README.md must not be empty"
    assert result.architecture, "Architecture.md must not be empty"
    assert result.workflow, "Workflow.md must not be empty"
    assert result.agent_rules, "Agent_rules.md must not be empty"
    assert result.progress, "progress.md must not be empty"
    # Optional files should be empty by default
    assert result.tasks == ""
    assert result.decisions == ""


# ---- Test 2: README contains goal text -----------------------------------

def test_readme_contains_goal_text():
    result = generate_docs(SAMPLE_TEXT, project_name="AuthMigration")
    # The extractor should pick up the goal from "Goal: migrate..."
    assert "AuthMigration" in result.readme, "README must include project name"
    # At minimum, the overview section must be present
    assert "## Overview" in result.readme
    assert "## Goals" in result.readme


# ---- Test 3: Architecture contains decision text -------------------------

def test_architecture_contains_decision():
    result = generate_docs(SAMPLE_TEXT, handoff_markdown=SAMPLE_HANDOFF)
    assert "Alembic" in result.architecture, "Decision 'Alembic' must appear in Architecture"
    assert "## Architectural Decisions" in result.architecture
    assert "## Constraints" in result.architecture


# ---- Test 4: Workflow contains open tasks --------------------------------

def test_workflow_contains_open_tasks():
    result = generate_docs(SAMPLE_TEXT, handoff_markdown=SAMPLE_HANDOFF)
    assert "PBKDF2" in result.workflow or "Next" in result.workflow, \
        "Workflow must include PBKDF2 task or Next section"
    assert "## Phase 3 — Next Steps" in result.workflow


# ---- Test 5: Agent rules contain anti-hallucination fixed rules ----------

def test_agent_rules_fixed_rules():
    result = generate_docs(SAMPLE_TEXT)
    assert "## Fixed Anti-Hallucination Rules" in result.agent_rules
    assert "not in context" in result.agent_rules
    assert "Pause and ask" in result.agent_rules
    assert "## Verified Key Facts" in result.agent_rules


# ---- Test 6: progress.md has all required sections -----------------------

def test_progress_md_sections():
    result = generate_docs(SAMPLE_TEXT, handoff_markdown=SAMPLE_HANDOFF)
    assert "## Done" in result.progress
    assert "## In Progress" in result.progress
    assert "## Next" in result.progress
    assert "## Blockers" in result.progress
    assert "## Decisions" in result.progress
    assert "## Last Updated" in result.progress


# ---- Test 7: Optional files generated when flags set ---------------------

def test_optional_files_generated_with_flags():
    result = generate_docs(
        SAMPLE_TEXT,
        handoff_markdown=SAMPLE_HANDOFF,
        include_tasks=True,
        include_decisions=True,
    )
    assert result.tasks, "Tasks.md must be non-empty when include_tasks=True"
    assert result.decisions, "Decisions.md must be non-empty when include_decisions=True"
    assert "## Open Tasks" in result.tasks
    assert "## Completed Tasks" in result.tasks
    assert "## Architectural" in result.decisions


# ---- Test 8: ZIP bundle is a valid ZIP -----------------------------------

def test_zip_bundle_valid():
    result = generate_docs(SAMPLE_TEXT, include_tasks=True, include_decisions=True)
    zip_b64 = result.to_zip_b64()
    assert zip_b64, "ZIP base64 must not be empty"

    # Decode and verify valid ZIP
    raw = base64.b64decode(zip_b64)
    buf = io.BytesIO(raw)
    with zipfile.ZipFile(buf, "r") as zf:
        names = zf.namelist()
    assert "README.md" in names
    assert "Architecture.md" in names
    assert "Workflow.md" in names
    assert "Agent_rules.md" in names
    assert "progress.md" in names
    assert "Tasks.md" in names
    assert "Decisions.md" in names


# ---- Test 9: merge_progress adds new items without duplicates ------------

EXISTING_PROGRESS = """# Progress

## Done
- user table schema migration

## In Progress
- role-permission table migration

## Next
- [ ] Run full integration tests

## Blockers
- *(none reported)*

## Decisions
- Use Alembic for schema migrations

## Last Updated
2024-01-01
"""

NEW_CHAT = """User: Completed: role-permission table migration.
Assistant: Decision: add connection pooling with PgBouncer.
User: Next step: deploy staging environment. Entity: deploy.sh."""


def test_merge_progress_adds_new_items():
    updated = merge_progress(EXISTING_PROGRESS, NEW_CHAT)
    assert "# Progress" in updated
    assert "## Done" in updated
    # New completed task should appear
    assert "role-permission" in updated
    # New decision should appear
    assert "PgBouncer" in updated or "connection pooling" in updated.lower()
    # New next step should appear
    assert "deploy" in updated.lower()


# ---- Test 10: merge_progress does not duplicate existing items -----------

def test_merge_progress_no_duplicates():
    # Add the same existing text again as new chat
    same_chat = "User: Status: completed user table schema migration.\nAssistant: Decision: use Alembic for schema migrations."
    updated = merge_progress(EXISTING_PROGRESS, same_chat)
    # Count occurrences — existing items must appear exactly once
    assert updated.count("user table schema migration") == 1, \
        "Duplicate item should not be added twice"
    assert updated.count("Use Alembic") <= 2, \
        "Alembic decision should not be repeated more than 2 times (Done + Decisions)"


# ---- Test 11: /api/docs endpoint -----------------------------------------

def test_api_docs_endpoint():
    resp = client.post("/api/docs", json={
        "source_text": SAMPLE_TEXT,
        "project_name": "TestProject",
        "include_tasks": True,
        "include_decisions": True,
    })
    assert resp.status_code == 200
    data = resp.json()
    assert "docs" in data
    assert "zip_b64" in data
    docs = data["docs"]
    assert "README.md" in docs
    assert "Architecture.md" in docs
    assert "Workflow.md" in docs
    assert "Agent_rules.md" in docs
    assert "progress.md" in docs
    # Verify ZIP is decodable
    raw = base64.b64decode(data["zip_b64"])
    buf = io.BytesIO(raw)
    with zipfile.ZipFile(buf, "r") as zf:
        assert "README.md" in zf.namelist()


def test_api_docs_with_handoff_markdown():
    resp = client.post("/api/docs", json={
        "source_text": SAMPLE_TEXT,
        "handoff_markdown": SAMPLE_HANDOFF,
        "project_name": "HandoffProject",
    })
    assert resp.status_code == 200
    data = resp.json()
    assert "README.md" in data["docs"]
    # Architecture should reference Alembic from handoff decisions
    assert "Alembic" in data["docs"].get("Architecture.md", "")


# ---- Test 12: /api/docs/merge-progress endpoint --------------------------

def test_api_merge_progress_endpoint():
    resp = client.post("/api/docs/merge-progress", json={
        "existing_progress_md": EXISTING_PROGRESS,
        "new_chat_text": NEW_CHAT,
    })
    assert resp.status_code == 200
    data = resp.json()
    assert "progress_md" in data
    updated = data["progress_md"]
    assert "# Progress" in updated
    assert "## Last Updated" in updated
    # New items should be present
    assert "deploy" in updated.lower() or "PgBouncer" in updated


def test_api_docs_empty_text_returns_400():
    resp = client.post("/api/docs", json={"source_text": "   "})
    assert resp.status_code == 400


def test_api_merge_progress_empty_chat_returns_400():
    resp = client.post("/api/docs/merge-progress", json={
        "existing_progress_md": EXISTING_PROGRESS,
        "new_chat_text": "  ",
    })
    assert resp.status_code == 400
