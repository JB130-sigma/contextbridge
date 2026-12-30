"""Tests for Stage 1 Conversation Parser."""

import pytest
from contextbridge.parser import Turn, parse_json, parse_transcript


def test_parse_json_dict_and_string():
    """Verify JSON parsing from Python list and JSON string."""
    raw = [
        {"role": "user", "content": "How do I sort a list in Python?"},
        {"role": "assistant", "text": "Use `sorted()` or `list.sort()`."},
    ]
    turns = parse_json(raw)
    assert len(turns) == 2
    assert turns[0].index == 0
    assert turns[0].role == "user"
    assert turns[0].text == "How do I sort a list in Python?"
    assert turns[1].index == 1
    assert turns[1].role == "assistant"
    assert "sorted()" in turns[1].text

    json_str = '[{"role": "human", "content": "Hello"}, {"role": "ai", "content": "Hi"}]'
    str_turns = parse_json(json_str)
    assert len(str_turns) == 2
    assert str_turns[0].role == "user"
    assert str_turns[1].role == "assistant"


def test_parse_transcript():
    """Verify parsing markdown / plain text conversation transcript."""
    transcript = """
User: We need to build an auth service.
Use JWT tokens.

Assistant: Understood. Let's use PyJWT for implementation.

User: Keep it minimal.
"""
    turns = parse_transcript(transcript)
    assert len(turns) == 3
    assert turns[0].index == 0
    assert turns[0].role == "user"
    assert "build an auth service" in turns[0].text
    assert turns[1].index == 1
    assert turns[1].role == "assistant"
    assert "PyJWT" in turns[1].text
    assert turns[2].index == 2
    assert turns[2].role == "user"


def test_code_block_extraction():
    """Verify code block preservation and metadata extraction."""
    transcript = """User: Here is the snippet:
```python
def add(a, b):
    return a + b
```
Please refactor it."""
    turns = parse_transcript(transcript)
    assert len(turns) == 1
    turn = turns[0]
    assert turn.metadata["has_code"] is True
    blocks = turn.metadata["code_blocks"]
    assert len(blocks) == 1
    assert blocks[0]["language"] == "python"
    assert "def add(a, b):" in blocks[0]["code"]
    assert "```python" in turn.text


def test_empty_and_invalid_inputs():
    """Verify parser robustness on empty and invalid inputs."""
    assert parse_transcript("") == []
    assert parse_transcript("   \n\t  ") == []
    assert parse_json([]) == []

    with pytest.raises(ValueError):
        parse_json('{"key": "value"}')
