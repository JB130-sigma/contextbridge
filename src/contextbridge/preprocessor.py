"""Turn preprocessing and technical content protection for ContextBridge.

Cleans and normalizes turn text, segments into sentences and tokens, and protects
technical spans (code blocks, inline code, file paths, and identifiers) so they
are not corrupted and remain recoverable.
"""

from dataclasses import dataclass, field
import re
from typing import List
from contextbridge.parser import Turn


@dataclass
class ProtectedSpan:
    """Represents a protected region of text such as code, paths, or identifiers."""

    start: int
    end: int
    text: str
    span_type: str


@dataclass
class PreprocessedSentence:
    """A sentence unit within a turn, containing tokens and character offsets."""

    text: str
    tokens: List[str]
    start_char: int
    end_char: int


@dataclass
class PreprocessedTurn:
    """A fully preprocessed turn with preserved originals and structured units."""

    turn: Turn
    original_text: str
    normalized_text: str
    protected_spans: List[ProtectedSpan] = field(default_factory=list)
    sentences: List[PreprocessedSentence] = field(default_factory=list)


CODE_FENCE_REGEX = re.compile(r"```[a-zA-Z0-9_\-\.]*\n.*?```", re.DOTALL)
INLINE_CODE_REGEX = re.compile(r"`[^`\n]+`")
FILE_PATH_OR_URL_REGEX = re.compile(
    r"(?:https?://[^\s]+|(?:[a-zA-Z0-9_.\-]+/)+[a-zA-Z0-9_.\-]+|\b[a-zA-Z0-9_.\-]+\.[a-zA-Z0-9_]{2,4}\b)"
)
TOKEN_REGEX = re.compile(r"[a-zA-Z0-9_\.\-]+|[^\s\w]")


def extract_protected_spans(text: str) -> List[ProtectedSpan]:
    """Find and tag technical content spans that must be protected."""
    spans: List[ProtectedSpan] = []
    occupied: List[tuple[int, int]] = []

    def is_overlapping(start: int, end: int) -> bool:
        return any(start < o_end and end > o_start for o_start, o_end in occupied)

    # 1. Code fences
    for m in CODE_FENCE_REGEX.finditer(text):
        spans.append(
            ProtectedSpan(
                start=m.start(),
                end=m.end(),
                text=m.group(),
                span_type="code_fence",
            )
        )
        occupied.append((m.start(), m.end()))

    # 2. Inline code
    for m in INLINE_CODE_REGEX.finditer(text):
        if not is_overlapping(m.start(), m.end()):
            spans.append(
                ProtectedSpan(
                    start=m.start(),
                    end=m.end(),
                    text=m.group(),
                    span_type="inline_code",
                )
            )
            occupied.append((m.start(), m.end()))

    # 3. File paths / URLs
    for m in FILE_PATH_OR_URL_REGEX.finditer(text):
        if not is_overlapping(m.start(), m.end()):
            spans.append(
                ProtectedSpan(
                    start=m.start(),
                    end=m.end(),
                    text=m.group(),
                    span_type="file_path_or_url",
                )
            )
            occupied.append((m.start(), m.end()))

    spans.sort(key=lambda s: s.start)
    return spans


def _split_into_sentences(text: str, protected_spans: List[ProtectedSpan]) -> List[PreprocessedSentence]:
    """Split text into sentences while respecting protected span boundaries."""
    if not text.strip():
        return []

    # Identify protected boundary intervals
    protected_intervals = [(s.start, s.end) for s in protected_spans]

    def in_protected(idx: int) -> bool:
        return any(start <= idx < end for start, end in protected_intervals)

    sentence_bounds: List[int] = [0]
    sentence_end_pattern = re.compile(r"([.!?]+(?:\s+|\n+|$))")

    for match in sentence_end_pattern.finditer(text):
        end_idx = match.end()
        # If the split is not inside a protected span, it is a valid sentence break
        if not in_protected(match.start()):
            sentence_bounds.append(end_idx)

    if sentence_bounds[-1] != len(text):
        sentence_bounds.append(len(text))

    sentences: List[PreprocessedSentence] = []
    for i in range(len(sentence_bounds) - 1):
        s_start = sentence_bounds[i]
        s_end = sentence_bounds[i + 1]
        raw_sent = text[s_start:s_end].strip()
        if raw_sent:
            tokens = TOKEN_REGEX.findall(raw_sent)
            sentences.append(
                PreprocessedSentence(
                    text=raw_sent,
                    tokens=tokens,
                    start_char=s_start,
                    end_char=s_end,
                )
            )

    return sentences


def normalize_text(text: str) -> str:
    """Normalize whitespace and standard line breaks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse multiple consecutive empty lines to two
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def preprocess_turn(turn: Turn) -> PreprocessedTurn:
    """Clean and preprocess a single conversation turn."""
    original = turn.text
    normalized = normalize_text(original)
    spans = extract_protected_spans(normalized)
    sentences = _split_into_sentences(normalized, spans)

    return PreprocessedTurn(
        turn=turn,
        original_text=original,
        normalized_text=normalized,
        protected_spans=spans,
        sentences=sentences,
    )


def preprocess_turns(turns: List[Turn]) -> List[PreprocessedTurn]:
    """Preprocess a sequence of conversation turns."""
    return [preprocess_turn(turn) for turn in turns]
