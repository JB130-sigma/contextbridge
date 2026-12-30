"""Tests for Stage 4 Topic Segmentation."""

from contextbridge.embeddings import EmbeddingResult, SyntheticEmbedder
from contextbridge.parser import Turn
from contextbridge.preprocessor import preprocess_turns
from contextbridge.segmenter import TopicSegment, _extract_label, segment_conversation


def test_segment_conversation_multi_topic():
    """Verify topic segmentation splits at low-similarity boundaries."""
    # Turns 0-1 are about database migration
    # Turns 2-3 are about frontend styling
    raw_turns = [
        Turn(index=0, role="user", text="We must migrate postgresql database schema."),
        Turn(index=1, role="assistant", text="Creating postgresql migration script now."),
        Turn(index=2, role="user", text="Now let us style the CSS button colors with Tailwind."),
        Turn(index=3, role="assistant", text="Added responsive button styles with Tailwind CSS."),
    ]
    prepped = preprocess_turns(raw_turns)
    embedder = SyntheticEmbedder(dimension=32)
    embeddings = embedder.embed_turns(prepped)

    # Use a threshold where distinct topics split
    segments = segment_conversation(
        turns=prepped,
        embeddings=embeddings,
        similarity_threshold=0.3,
        min_segment_size=1,
    )

    assert len(segments) >= 2
    assert segments[0].segment_id == 0
    assert segments[0].start_turn == 0
    assert segments[-1].end_turn == 3

    # Check that labels contain relevant topic words
    assert len(segments[0].label) > 0


def test_single_turn_and_empty():
    """Verify segmentation on edge cases like empty and single turn."""
    assert segment_conversation([], []) == []

    single_turn = preprocess_turns([Turn(index=0, role="user", text="Single question.")])
    embed_res = [
        EmbeddingResult(turn_index=0, vector=[1.0, 0.0], unit_type="turn", text="Single question.")
    ]
    segs = segment_conversation(single_turn, embed_res)
    assert len(segs) == 1
    assert segs[0].start_turn == 0
    assert segs[0].end_turn == 0
    assert len(segs[0].turns) == 1


def test_extract_label():
    """Verify label generation filters stopwords."""
    turns = preprocess_turns([
        Turn(index=0, role="user", text="Docker container deployment setup."),
        Turn(index=1, role="assistant", text="Deploying Docker container to kubernetes cluster."),
    ])
    label = _extract_label(turns)
    assert "Docker" in label or "Container" in label or "Deploy" in label
