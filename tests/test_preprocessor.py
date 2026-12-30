"""Tests for Stage 2 Preprocessing."""

from contextbridge.parser import Turn
from contextbridge.preprocessor import (
    extract_protected_spans,
    preprocess_turn,
    preprocess_turns,
)


def test_extract_protected_spans():
    """Verify detection of code fences, inline code, and file paths."""
    text = (
        "Check file `config.py` at src/contextbridge/config.py.\n"
        "```python\n"
        "import os\n"
        "print(os.name)\n"
        "```\n"
        "Also visit https://example.com/docs."
    )
    spans = extract_protected_spans(text)
    types = [s.span_type for s in spans]

    assert "code_fence" in types
    assert "inline_code" in types
    assert "file_path_or_url" in types

    code_fence = next(s for s in spans if s.span_type == "code_fence")
    assert "import os" in code_fence.text


def test_preprocess_turn_sentences_and_tokens():
    """Verify sentence segmentation preserves protected units unbroken."""
    turn = Turn(
        index=0,
        role="user",
        text="Please fix `obj.attr` in main.py. It failed! Here is code:\n```python\nx = 1.0\n```\nDone.",
    )
    prep = preprocess_turn(turn)

    assert prep.original_text == turn.text
    assert len(prep.sentences) >= 3
    # Check that code block with dot was not split in half
    code_sents = [s for s in prep.sentences if "```python" in s.text]
    assert len(code_sents) == 1
    assert "1.0" in code_sents[0].text

    # Check tokens exist
    assert len(prep.sentences[0].tokens) > 0


def test_preprocess_turns_sequence():
    """Verify batch turn preprocessing."""
    turns = [
        Turn(index=0, role="user", text="First step."),
        Turn(index=1, role="assistant", text="Second step with `var_x`."),
    ]
    prepped = preprocess_turns(turns)
    assert len(prepped) == 2
    assert prepped[0].turn.index == 0
    assert prepped[1].turn.index == 1
    assert len(prepped[1].protected_spans) == 1
    assert prepped[1].protected_spans[0].text == "`var_x`"


def test_empty_turn():
    """Verify handling of empty turn text."""
    turn = Turn(index=0, role="system", text="   ")
    prep = preprocess_turn(turn)
    assert prep.normalized_text == ""
    assert len(prep.sentences) == 0
    assert len(prep.protected_spans) == 0
