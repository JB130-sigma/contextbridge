"""Tests for Key Facts extraction and enhanced parser capabilities."""

from contextbridge.facts import (
    KeyFact,
    extract_key_facts,
    extract_key_facts_from_text,
    verify_fact_verbatim,
)
from contextbridge.parser import Turn, parse_transcript, scrub_chat_noise
from contextbridge.preprocessor import preprocess_turns
from contextbridge.extractor import extract_items_from_turns, ITEM_TYPES


def test_extract_key_facts_comprehensive():
    """Verify high-precision extraction across all 6 fact categories with 100% verbatim guarantee."""
    sample = """
    User: We are deploying to https://api.production.internal/v2 on port 8000.
    Config file is located at `configs/prod.yaml` and code is in `src/service/worker.py`.
    Make sure to run `python -m pytest tests/` before deployment.
    Requires Python 3.11.3 and fastembed>=0.2.0. Memory limit is 512MB with budget 1000 tokens.
    DATABASE_URL must be set and UserManager initialized.
    """
    facts = extract_key_facts_from_text(sample, turn_index=0)
    fact_texts = {f.text for f in facts}
    fact_types = {f.fact_type for f in facts}

    # Verify category coverage
    assert "url" in fact_types
    assert "path" in fact_types
    assert "command" in fact_types
    assert "version" in fact_types
    assert "number" in fact_types
    assert "identifier" in fact_types

    # Verify specific items
    assert "https://api.production.internal/v2" in fact_texts
    assert "port 8000" in fact_texts
    assert "configs/prod.yaml" in fact_texts
    assert "src/service/worker.py" in fact_texts
    assert "python -m pytest tests/" in fact_texts
    assert "Python 3.11.3" in fact_texts
    assert "DATABASE_URL" in fact_texts

    # Guarantee 100% verbatim presence
    for f in facts:
        assert verify_fact_verbatim(f.text, sample), f"Fact '{f.text}' failed verbatim presence check!"


def test_scrub_chat_noise():
    """Verify that web chat UI artifacts (Copy buttons, timestamps, feedback) are scrubbed."""
    dirty_chat = """
    You said:
    How do I set up SQLite?
    10:45 AM
    ChatGPT said:
    Copy code
    Use `sqlite3.connect('app.db')`.
    Regenerate
    Was this response better or worse?
    """
    turns = parse_transcript(dirty_chat)
    assert len(turns) == 2
    assert turns[0].role == "user"
    assert turns[1].role == "assistant"

    # Verify UI noise is scrubbed
    full_text = " ".join(t.text for t in turns)
    assert "Copy code" not in full_text
    assert "Regenerate" not in full_text
    assert "Was this response better or worse?" not in full_text
    assert "10:45 AM" not in full_text
    assert "sqlite3.connect" in turns[1].text


def test_multi_speaker_detection():
    """Verify recognition of various speaker prefixes without printing labels in content."""
    chat = """
    You said:
    Phase 1 completed.
    Claude:
    Decision: proceed with Phase 2.
    Human:
    Requirement: must support offline mode.
    AI:
    Agreed.
    """
    turns = parse_transcript(chat)
    assert len(turns) == 4
    assert turns[0].role == "user"
    assert turns[1].role == "assistant"
    assert turns[2].role == "user"
    assert turns[3].role == "assistant"
    # Ensure speaker header prefix is NOT duplicated in turn text
    assert not turns[0].text.startswith("You said:")
    assert not turns[1].text.startswith("Claude:")


def test_new_card_types_extraction():
    """Verify extraction of open_task, state, artifact, and fact cards."""
    turns = [
        Turn(
            index=0,
            role="user",
            text="Milestone: alpha release. [ ] TODO: write integration tests. Output saved in `dist/bundle.js`.",
            metadata={"code_blocks": [{"language": "python", "code": "print('hello')"}]},
        )
    ]
    prepped = preprocess_turns(turns)
    items = extract_items_from_turns(prepped)
    types_found = {i.item_type for i in items}

    assert "state" in types_found or "current_state" in types_found
    assert "open_task" in types_found
    assert "artifact" in types_found
    assert "fact" in types_found

    for itm in items:
        assert itm.item_type in ITEM_TYPES


def test_unbackticked_tech_tool_and_project_declarations():
    """Verify extraction of tools and project names even when written without backticks or paths."""
    text = "We decided to build with FastAPI, PostgreSQL, and Docker. Project: FormFiller. Model: Ollama."
    facts = extract_key_facts(text)
    fact_texts = {f.text for f in facts}
    fact_types = {f.fact_type for f in facts}

    assert "FastAPI" in fact_texts
    assert "PostgreSQL" in fact_texts
    assert "Docker" in fact_texts
    assert "FormFiller" in fact_texts
    assert "Ollama" in fact_texts
    assert "tool" in fact_types
    assert "project" in fact_types

    # Ensure 100% verbatim verification
    for f in facts:
        assert verify_fact_verbatim(f.text, text)


def test_advanced_chat_ui_noise_scrubbing():
    """Verify scrubbing of model headers, thinking accordions, date dividers, and shell prompts."""
    raw = """
    Yesterday at 4:15 PM
    Claude 3.5 Sonnet
    Thought for 15 seconds
    Searched 4 sites
    Here is how to run the app:
    PS C:\\Users\\Dev>
    python -m pytest
    Was this response better or worse?
    """
    cleaned = scrub_chat_noise(raw)
    assert "Yesterday" not in cleaned
    assert "Claude 3.5 Sonnet" not in cleaned
    assert "Thought for 15 seconds" not in cleaned
    assert "Searched 4 sites" not in cleaned
    assert "Was this response better or worse?" not in cleaned
    assert "python -m pytest" in cleaned
