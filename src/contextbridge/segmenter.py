"""Topic segmentation module for ContextBridge.

Divides a conversation into coherent topic segments based on semantic
embedding transitions and content similarity, assigning start/end turn indices
and topic labels.
"""

from collections import Counter
from dataclasses import dataclass, field
import re
from typing import List, Optional
from contextbridge.embeddings import EmbeddingResult, cosine_similarity
from contextbridge.preprocessor import PreprocessedTurn

COMMON_STOP_WORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can", "can't", "cannot", "could",
    "couldn't", "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down",
    "during", "each", "few", "for", "from", "further", "had", "hadn't", "has",
    "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her",
    "here", "here's", "hers", "herself", "him", "himself", "his", "how", "how's",
    "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it",
    "it's", "its", "itself", "let's", "me", "more", "most", "mustn't", "my",
    "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other",
    "ought", "our", "ours", "ourselves", "out", "over", "own", "same", "shan't",
    "she", "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
    "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
    "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
    "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves", "yes", "ok", "please", "thanks", "hello", "hi",
}


@dataclass
class TopicSegment:
    """A coherent slice of conversational turns belonging to one topic."""

    segment_id: int
    start_turn: int
    end_turn: int
    turns: List[PreprocessedTurn] = field(default_factory=list)
    label: str = ""


def _extract_label(turns: List[PreprocessedTurn], max_words: int = 3) -> str:
    """Generate a short topic label from dominant non-stop tokens."""
    tokens: List[str] = []
    for turn in turns:
        words = re.findall(r"\b[a-zA-Z]{3,}\b", turn.normalized_text.lower())
        tokens.extend([w for w in words if w not in COMMON_STOP_WORDS])

    if not tokens:
        return f"Topic (Turns {turns[0].turn.index}-{turns[-1].turn.index})"

    counts = Counter(tokens)
    top_words = [word for word, _ in counts.most_common(max_words)]
    return " / ".join(top_words).title()


def segment_conversation(
    turns: List[PreprocessedTurn],
    embeddings: List[EmbeddingResult],
    similarity_threshold: float = 0.4,
    min_segment_size: int = 1,
) -> List[TopicSegment]:
    """Segment conversation turns into coherent topic units.

    Args:
        turns: Preprocessed conversation turns.
        embeddings: Turn-level embeddings corresponding to the turns.
        similarity_threshold: Cosine similarity below which a topic shift is proposed.
        min_segment_size: Minimum number of turns in a single segment.

    Returns:
        List of TopicSegment objects with turn bounds and labels.
    """
    if not turns:
        return []

    if len(turns) <= min_segment_size:
        return [
            TopicSegment(
                segment_id=0,
                start_turn=turns[0].turn.index,
                end_turn=turns[-1].turn.index,
                turns=turns,
                label=_extract_label(turns),
            )
        ]

    # Map turn index to embedding vector
    vec_map = {e.turn_index: e.vector for e in embeddings if e.unit_type == "turn"}

    # Detect boundary split indices
    split_indices = [0]
    for i in range(len(turns) - 1):
        curr_turn = turns[i]
        next_turn = turns[i + 1]

        v1 = vec_map.get(curr_turn.turn.index)
        v2 = vec_map.get(next_turn.turn.index)

        if v1 is not None and v2 is not None:
            sim = cosine_similarity(v1, v2)
        else:
            sim = 1.0

        # Topic boundary when similarity drops below threshold
        # and current segment satisfies min_segment_size
        turns_in_curr_seg = (i + 1) - split_indices[-1]
        remaining_turns = len(turns) - (i + 1)

        if (
            sim < similarity_threshold
            and turns_in_curr_seg >= min_segment_size
            and remaining_turns >= min_segment_size
        ):
            split_indices.append(i + 1)

    split_indices.append(len(turns))

    segments: List[TopicSegment] = []
    for s_id in range(len(split_indices) - 1):
        start_idx = split_indices[s_id]
        end_idx = split_indices[s_id + 1]
        seg_turns = turns[start_idx:end_idx]
        segments.append(
            TopicSegment(
                segment_id=s_id,
                start_turn=seg_turns[0].turn.index,
                end_turn=seg_turns[-1].turn.index,
                turns=seg_turns,
                label=_extract_label(seg_turns),
            )
        )

    return segments
