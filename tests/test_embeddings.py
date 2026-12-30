"""Tests for Stage 3 Semantic Representation."""

import pytest
from contextbridge.embeddings import (
    EmbeddingResult,
    SyntheticEmbedder,
    cosine_similarity,
    get_embedder,
)
from contextbridge.parser import Turn
from contextbridge.preprocessor import preprocess_turns


def test_cosine_similarity():
    """Verify cosine similarity calculation."""
    vec1 = [1.0, 0.0, 0.0]
    vec2 = [1.0, 0.0, 0.0]
    vec3 = [0.0, 1.0, 0.0]

    assert pytest.approx(cosine_similarity(vec1, vec2), 0.001) == 1.0
    assert pytest.approx(cosine_similarity(vec1, vec3), 0.001) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 1.0]) == 0.0


def test_synthetic_embedder_turn_level():
    """Verify turn embedding generation linked to turn indices."""
    embedder = SyntheticEmbedder(dimension=16)
    raw_turns = [
        Turn(index=0, role="user", text="How to configure database?"),
        Turn(index=1, role="assistant", text="Edit database config file."),
    ]
    prepped = preprocess_turns(raw_turns)
    results = embedder.embed_turns(prepped)

    assert len(results) == 2
    assert results[0].turn_index == 0
    assert results[0].unit_type == "turn"
    assert len(results[0].vector) == 16
    assert results[1].turn_index == 1
    assert results[1].unit_type == "turn"


def test_synthetic_embedder_sentence_level():
    """Verify sentence embedding generation linked to turn and sentence indices."""
    embedder = SyntheticEmbedder(dimension=16)
    raw_turns = [
        Turn(index=5, role="user", text="First goal. Second goal."),
    ]
    prepped = preprocess_turns(raw_turns)
    results = embedder.embed_sentences(prepped)

    assert len(results) == 2
    assert results[0].turn_index == 5
    assert results[0].sentence_index == 0
    assert results[0].unit_type == "sentence"
    assert results[1].turn_index == 5
    assert results[1].sentence_index == 1


def test_embedder_factory():
    """Verify embedder factory function."""
    synth = get_embedder("synthetic")
    assert isinstance(synth, SyntheticEmbedder)

    empty_res = synth.embed_turns([])
    assert empty_res == []

    empty_sent_res = synth.embed_sentences([])
    assert empty_sent_res == []
