"""Conversation parser for ContextBridge.

Converts raw conversation inputs (transcripts, JSON exports) into structured,
indexed Turn objects with preserved code blocks and metadata.
"""

from dataclasses import dataclass, field
import json
import re
from typing import Any, Dict, List, Union


ROLE_ALIASES = {
    "user": "user",
    "human": "user",
    "you": "user",
    "you said": "user",
    "assistant": "assistant",
    "chatgpt": "assistant",
    "chatgpt said": "assistant",
    "claude": "assistant",
    "model": "assistant",
    "ai": "assistant",
    "system": "system",
}

CODE_BLOCK_PATTERN = re.compile(r"```([a-zA-Z0-9_\-\.]*)\n(.*?)```", re.DOTALL)

# Detect multi-platform conversational turn headers (ChatGPT, Claude, standard markdown, Slack/Discord exports)
TRANSCRIPT_HEADER_PATTERN = re.compile(
    r"^[ \t]*(?:###\s*|\*\*)?(?:User|Human|You(?:\s+said)?|Assistant|AI|Model|ChatGPT(?:\s+said)?|Claude|System)(?:\*\*)?:\s*",
    re.IGNORECASE | re.MULTILINE,
)

# Comprehensive web chat UI artifacts, feedback prompts, model badges, and system noise to scrub
UI_NOISE_LINE_PATTERNS = [
    # Action buttons
    re.compile(r"^\s*(?:Copy|Copy code|Regenerate|Regenerate response|Share|Edit|Read aloud|Export|Retry|Modify|View other drafts|Thumbs up|Thumbs down)\s*$", re.I),
    # Feedback prompts
    re.compile(r"^\s*(?:Was this response better or worse\?|Bad response|Good response|Helpful|Unhelpful|Report content)\s*$", re.I),
    # Standalone model/engine badges on their own line
    re.compile(r"^\s*(?:ChatGPT|Claude(?:\s+3(?:\.5)?\s+(?:Sonnet|Opus|Haiku))?|Gemini(?:\s+(?:1\.5|2\.0)\s+(?:Pro|Flash))?|GPT-4o(?:-mini)?|DeepSeek-(?:V3|R1))\s*$", re.I),
    # Thinking and search accordions
    re.compile(r"^\s*(?:Searched \d+ sites?|Thought for \d+ seconds?|Thinking Process:?|Show thinking|Hide thinking|Finished in \d+(?:\.\d+)?s|Tokens:\s*\d+)\s*$", re.I),
    # Date dividers and timestamps
    re.compile(r"^\s*\[?(?:\d{1,2}:\d{2}(?::\d{2})?\s*(?:AM|PM|am|pm)?|\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2})?)\]?\s*$"),
    re.compile(r"^\s*(?:Yesterday|Today|Previous \d+ days?)\s*(?:at\s+\d{1,2}:\d{2}\s*(?:AM|PM|am|pm)?)?\s*$", re.I),
    re.compile(r"^\s*(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}(?:,\s*\d{4})?\s*$", re.I),
    re.compile(r"^\s*(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun),\s+[A-Za-z]+\s+\d{1,2}(?:,\s*\d{4})?\s*$", re.I),
    # Terminal shell noise lines
    re.compile(r"^\s*(?:PS\s+[A-Z]:\\[^>]*>|\(base\)|\(venv\)|[$#]\s*$)\s*"),
]


def scrub_chat_noise(text: str) -> str:
    """Strip web chat UI artifacts (Copy buttons, timestamps, feedback prompts)."""
    lines = text.split("\n")
    cleaned_lines: List[str] = []
    for line in lines:
        if any(pat.match(line) for pat in UI_NOISE_LINE_PATTERNS):
            continue
        cleaned_lines.append(line)
    result = "\n".join(cleaned_lines)
    # Remove inline timestamps at the start of turns (e.g. '[10:45 AM] Can you help...')
    result = re.sub(r"^\s*\[\d{1,2}:\d{2}(?::\d{2})?\s*(?:AM|PM|am|pm)?\]\s*", "", result, flags=re.MULTILINE)
    return result.strip()


@dataclass
class Turn:
    """Represents a single conversational turn."""

    index: int
    role: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


def _extract_code_blocks(text: str) -> List[Dict[str, str]]:
    """Extract code fence blocks and their languages from text."""
    blocks = []
    for match in CODE_BLOCK_PATTERN.finditer(text):
        lang = match.group(1).strip()
        code = match.group(2)
        blocks.append({"language": lang, "code": code})
    return blocks


def parse_json(data: Union[str, List[Dict[str, Any]]]) -> List[Turn]:
    """Parse a list of turn dicts or a JSON string into structured Turn objects."""
    if isinstance(data, str):
        raw_items = json.loads(data)
    else:
        raw_items = data

    if not isinstance(raw_items, list):
        raise ValueError("JSON input must be a list of turn objects.")

    turns: List[Turn] = []
    for idx, item in enumerate(raw_items):
        raw_role = str(item.get("role", "user")).strip().lower()
        role = ROLE_ALIASES.get(raw_role, raw_role)
        raw_text = str(item.get("text") or item.get("content") or "").strip()
        cleaned_text = scrub_chat_noise(raw_text)

        meta = dict(item.get("metadata", {}))
        meta["speaker_raw"] = raw_role
        code_blocks = _extract_code_blocks(cleaned_text)
        meta["has_code"] = len(code_blocks) > 0
        if code_blocks:
            meta["code_blocks"] = code_blocks

        turns.append(Turn(index=idx, role=role, text=cleaned_text, metadata=meta))

    return turns


def parse_transcript(text: str) -> List[Turn]:
    """Parse chat transcripts or plain text into structured Turn objects with noise scrubbing."""
    cleaned_input = scrub_chat_noise(text)
    matches = list(TRANSCRIPT_HEADER_PATTERN.finditer(cleaned_input))

    if not matches:
        stripped = cleaned_input.strip()
        if not stripped:
            return []
        # Plain text / corpus fallback — split into paragraph units
        paragraphs = re.split(r"\n{2,}|\n(?=\d+\.\s+|\={3,}|-{3,})", stripped)
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        if not paragraphs:
            return []
        turns: List[Turn] = []
        for idx, para in enumerate(paragraphs):
            code_blocks = _extract_code_blocks(para)
            turns.append(Turn(
                index=idx,
                role="user",
                text=para,
                metadata={
                    "speaker_raw": "user",
                    "has_code": len(code_blocks) > 0,
                    "code_blocks": code_blocks if code_blocks else [],
                },
            ))
        return turns

    turns: List[Turn] = []
    for i, match in enumerate(matches):
        raw_match = match.group(0).strip(" #*:\t\n").lower()
        role = ROLE_ALIASES.get(raw_match, "user")
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(cleaned_input)
        turn_text = scrub_chat_noise(cleaned_input[start:end].strip())

        code_blocks = _extract_code_blocks(turn_text)
        meta: Dict[str, Any] = {
            "speaker_raw": raw_match,
            "has_code": len(code_blocks) > 0,
        }
        if code_blocks:
            meta["code_blocks"] = code_blocks

        turns.append(Turn(index=i, role=role, text=turn_text, metadata=meta))

    return turns
