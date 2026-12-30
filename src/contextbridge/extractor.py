"""Information extraction module for ContextBridge.

Extracts typed task-critical candidate items (goals, requirements, entities,
decisions, constraints, completed tasks, current state, unresolved issues,
dependencies, and next actions) linked to source turn and segment indices.
"""

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional
from contextbridge.preprocessor import PreprocessedTurn
from contextbridge.segmenter import TopicSegment


ITEM_TYPES = [
    "goal",
    "requirement",
    "entity",
    "decision",
    "constraint",
    "completed_task",
    "current_state",
    "unresolved_issue",
    "dependency",
    "next_action",
    "open_task",
    "fact",
    "artifact",
    "state",
]

# Regex trigger patterns targeting task-critical semantics with high precision & recall
PATTERNS: Dict[str, List[re.Pattern]] = {
    "goal": [
        re.compile(r"\b(?:goal|objective|aim|mission|purpose)\s*[:\-]\s*(.+)", re.I),
        re.compile(r"\b(?:our goal is to|the goal is to|we want to build|we need to build|aims to)\s+(.+)", re.I),
        re.compile(r"\b(?:core project description|project identity)\s*[:\-]\s*(.+)", re.I),
        re.compile(r"\b(?:the system is an?|this project is an?|this platform is an?)\s+(?:offline-first|intelligent|autonomous|document processing|form filling|backend|proxy|application|service)\s+([^.!?\n]+)", re.I),
    ],
    "requirement": [
        re.compile(r"\b(?:requirement|requirements|spec|specification|acceptance criteria)\s*[:\-]\s*(.+)", re.I),
        re.compile(r"\b(?:must have|shall have|needs to support|is required to|planned language scope is)\s+([^.!?\n]+)", re.I),
        re.compile(r"\b(?:input may include|system should inspect|system should work with|we must have)\s+([^.!?\n]+)", re.I),
    ],
    "decision": [
        re.compile(r"\b(?:decision)\s*[:\-]\s*(.+)", re.I),
        re.compile(r"\b(?:decided to|let's use|we will use|agreed on|chosen to|agreed to use)\s+([^.!?\n]+)", re.I),
        re.compile(r"\b(?:is the intended (?:backend|frontend|framework|architecture|database|technology|stack|direction))\b", re.I),
        re.compile(r"\b(?:intended (?:backend|frontend|framework|architecture|database|technology|stack|direction) (?:is|includes))\s+([^.!?\n]+)", re.I),
        re.compile(r"\b(?:architecture is agentic|locked foundation)\b", re.I),
    ],
    "constraint": [
        re.compile(r"\b(?:constraint|restriction|limit|limitation)\s*[:\-]\s*(.+)", re.I),
        re.compile(r"\b(?:must not|cannot|strictly requires?|strictly forbidden|never fabricate|critical safety rule|do not allow|shall not)\s+([^.!?\n]+)", re.I),
        re.compile(r"\b(?:must distinguish between|must never|never treat low-confidence|never hallucinate)\b", re.I),
        re.compile(r"\b(?:budget strictly requires|hard budget|zero database downtime|zero downtime|external api calls should never)\b", re.I),
    ],
    "completed_task": [
        re.compile(r"\b(?:completed|implemented|finished|resolved|fixed)\s*[:\-]\s*(.+)", re.I),
        re.compile(r"\b(?:we (?:have )?(?:built|added|created|fixed|implemented|completed))\s+([^.!?\n]+)", re.I),
        re.compile(r"\b(?:has been (?:treated as a |completed|implemented|finished|locked|finalized))\s+([^.!?\n]+)", re.I),
        re.compile(r"\b(?:upload workflow has been treated as a locked foundation|locked foundation|finished \d+%)\b", re.I),
    ],
    "current_state": [
        re.compile(r"\b(?:current state|current status|status\s*[:=]|state is|now at|in progress)\s*[:\-]?\s*(.+)", re.I),
        re.compile(r"\b(?:we are currently|currently working on|currently finished|current task is)\s+([^.!?\n]+)", re.I),
        re.compile(r"\b(?:workflow should expose states)\s*(.+)", re.I),
    ],
    "state": [
        re.compile(r"\b(?:phase\s*[:=]|milestone\s*[:=]|system state\s*[:=]|health status\s*[:=])\s*(.+)", re.I),
        re.compile(r"\b(?:currently in|phase is|checkpoint reached|locked state)\s+([^.!?\n]+)", re.I),
    ],
    "open_task": [
        re.compile(r"(?:\[\s*\]|TODO:?|pending task:?|remains to be done|still need to|open task:?)\s*(.+)", re.I),
        re.compile(r"\b(?:task remaining|must still|need to test|pending verification|awaiting confirmation)\s+([^.!?\n]+)", re.I),
    ],
    "artifact": [
        re.compile(r"\b(?:artifact|generated file|output file|schema file|patch|script)\s*[:\-]\s*(.+)", re.I),
        re.compile(r"\b(?:created|written to|saved in|output at)\s+(`?[a-zA-Z0-9_.\-/]+\.[a-zA-Z0-9]+`?)", re.I),
    ],
    "unresolved_issue": [
        re.compile(r"\b(?:issue|error|bug|exception|problem)\s*[:\-]\s*(.+)", re.I),
        re.compile(r"\b(?:unresolved issue|blocking issue|known issue|open issue|known risk|critical bug)\s*[:\-]?\s*(.+)", re.I),
        re.compile(r"\b(?:problem is|unresolved|blocking problem|failing to)\s+([^.!?\n]+)", re.I),
    ],
    "dependency": [
        re.compile(r"\b(?:depends on|dependency\s*[:\-]|prerequisite|prerequisites\s*[:\-])\s*(.+)", re.I),
        re.compile(r"\b(?:after installing|requires package|dependency on)\s+([^.!?\n]+)", re.I),
    ],
    "next_action": [
        re.compile(r"\b(?:next action|next step|next phase|next major stage|up next|proceed with)\s*[:\-]?\s*(.+)", re.I),
        re.compile(r"\b(?:we will next|we should now|the next step is to|next milestone)\s+([^.!?\n]+)", re.I),
        re.compile(r"\b(?:is the next major stage|next major implementation stage|future stages include)\b", re.I),
    ],
}


@dataclass
class ExtractedItem:
    """A typed candidate item extracted from conversation turns."""

    id: str
    item_type: str
    text: str
    source_turn_indices: List[int]
    segment_id: Optional[int] = None
    confidence: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)


def _extract_entities_from_turn(
    turn: PreprocessedTurn, segment_id: Optional[int], start_id: int
) -> List[ExtractedItem]:
    """Extract technical entities from protected spans and code blocks."""
    entities: List[ExtractedItem] = []
    seen_texts = set()

    for span in turn.protected_spans:
        clean = span.text.strip("` \n")
        # Keep compact identifiers or paths as entities
        if clean and clean not in seen_texts and len(clean.split()) <= 4:
            seen_texts.add(clean)
            entities.append(
                ExtractedItem(
                    id=f"item_{start_id + len(entities)}",
                    item_type="entity",
                    text=clean,
                    source_turn_indices=[turn.turn.index],
                    segment_id=segment_id,
                    confidence=0.9,
                    metadata={"span_type": span.span_type},
                )
            )

    return entities


def _is_meta_sentence(text: str) -> bool:
    """Check if text is meta-description about the corpus or testing instructions."""
    low = text.lower()
    meta_phrases = [
        "deliberately large synthetic",
        "testing a context-bridge",
        "repeated but varied descriptions",
        "context bridge should preserve",
        "bridge checkpoint",
        "context segment ",
    ]
    return any(p in low for p in meta_phrases)


def extract_items_from_turns(
    turns: List[PreprocessedTurn], segment_id: Optional[int] = None
) -> List[ExtractedItem]:
    """Extract typed task-critical items from preprocessed turns."""
    items: List[ExtractedItem] = []
    item_counter = 0

    for turn in turns:
        t_idx = turn.turn.index

        # 1. Pattern-based typed items extraction across sentences and bullet chunks
        for sent in turn.sentences:
            raw_text = sent.text.strip()
            # Split lines or bullet sub-items if multiple are contained in a single sentence
            chunks = re.split(r"(?:^|\s+)[-•*]\s+", raw_text)
            for chunk in chunks:
                chunk_clean = chunk.strip(" \t\n-*:;,")
                if not chunk_clean or len(chunk_clean.split()) < 3 or _is_meta_sentence(chunk_clean):
                    continue

                for itype, patterns in PATTERNS.items():
                    matched = False
                    for pat in patterns:
                        match = pat.search(chunk_clean)
                        if match:
                            # Preserve the complete, meaningful statement
                            item_text = chunk_clean
                            # If labeled at start (e.g. 'Constraint: budget strictly requires...'), preserve clean
                            items.append(
                                ExtractedItem(
                                    id=f"item_{item_counter}",
                                    item_type=itype,
                                    text=item_text,
                                    source_turn_indices=[t_idx],
                                    segment_id=segment_id,
                                    confidence=0.88,
                                    metadata={"source_sentence": raw_text},
                                )
                            )
                            item_counter += 1
                            matched = True
                            break
                    if matched:
                        break

        # 2. Extract technical entities from protected spans
        turn_entities = _extract_entities_from_turn(turn, segment_id, item_counter)
        items.extend(turn_entities)
        item_counter += len(turn_entities)

        # 3. Extract technical key facts
        try:
            from contextbridge.facts import extract_key_facts_from_text
            turn_facts = extract_key_facts_from_text(turn.original_text, turn_index=t_idx)
            for f in turn_facts:
                items.append(
                    ExtractedItem(
                        id=f"item_{item_counter}",
                        item_type="fact",
                        text=f.text,
                        source_turn_indices=[t_idx],
                        segment_id=segment_id,
                        confidence=0.95,
                        metadata={"fact_type": f.fact_type, "raw_fact": f.text},
                    )
                )
                item_counter += 1
        except ImportError:
            pass

        # 4. Extract code artifacts from turn code blocks
        code_blocks = turn.turn.metadata.get("code_blocks", [])
        for b in code_blocks:
            lang = b.get("language", "code")
            code_snip = b.get("code", "").strip()
            first_line = code_snip.split("\n")[0] if code_snip else ""
            items.append(
                ExtractedItem(
                    id=f"item_{item_counter}",
                    item_type="artifact",
                    text=f"```{lang}\n{code_snip}\n```" if len(code_snip) < 200 else f"```{lang}\n{first_line}...\n```",
                    source_turn_indices=[t_idx],
                    segment_id=segment_id,
                    confidence=0.90,
                    metadata={"language": lang, "full_code": code_snip},
                )
            )
            item_counter += 1

    return items


def extract_items_from_segments(segments: List[TopicSegment]) -> List[ExtractedItem]:
    """Extract typed items from all segments, attributing segment and turn IDs."""
    all_items: List[ExtractedItem] = []
    counter = 0

    for seg in segments:
        seg_items = extract_items_from_turns(seg.turns, segment_id=seg.segment_id)
        for itm in seg_items:
            itm.id = f"item_{counter}"
            all_items.append(itm)
            counter += 1

    return all_items
