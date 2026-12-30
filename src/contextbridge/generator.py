"""Context pack generation module for ContextBridge.

Renders selected, budget-compliant content as a structured, typed context pack
in Markdown and JSON formats, complete with metadata (token count, budget,
original token count, and compression ratio).
"""

from dataclasses import asdict, dataclass, field
import json
from typing import Any, Dict, List, Optional
from contextbridge.compressor import CompressedContext, count_tokens
from contextbridge.scorer import ScoredItem

SECTION_TITLES: Dict[str, str] = {
    "goal": "Goals & Objectives",
    "current_state": "Current State",
    "state": "System State & Status",
    "decision": "Technical Decisions",
    "constraint": "Constraints",
    "requirement": "Requirements & Specifications",
    "next_action": "Next Actions",
    "open_task": "Open Tasks & Action Items",
    "completed_task": "Completed Work",
    "unresolved_issue": "Unresolved Issues",
    "dependency": "Dependencies & Prerequisites",
    "fact": "Key Technical Facts",
    "artifact": "Code & Artifacts",
    "entity": "Key Entities & References",
}

DEFAULT_SECTION_ORDER: List[str] = [
    "goal",
    "current_state",
    "state",
    "decision",
    "constraint",
    "requirement",
    "next_action",
    "open_task",
    "completed_task",
    "unresolved_issue",
    "dependency",
    "fact",
    "artifact",
    "entity",
]


@dataclass
class ContextPack:
    """The generated structured context pack with dual Markdown/JSON output."""

    markdown: str
    data: Dict[str, Any]
    token_count: int
    token_budget: int
    original_tokens: int
    compression_ratio: float

    def to_markdown(self) -> str:
        """Return the formatted markdown string."""
        return self.markdown

    def to_json(self, indent: int = 2) -> str:
        """Return the structured context pack as formatted JSON string."""
        return json.dumps(self.data, indent=indent)

    def to_dict(self) -> Dict[str, Any]:
        """Return the structured context pack dictionary."""
        return self.data


def generate_context_pack(
    compressed: CompressedContext,
    original_token_count: int,
    title: str = "ContextBridge Context Pack",
    section_order: Optional[List[str]] = None,
) -> ContextPack:
    """Generate a typed-section context pack from compressed items.

    Args:
        compressed: Output of stage 8 token-budget compression.
        original_token_count: Total tokens in the source conversation.
        title: Title header for the context pack document.
        section_order: Optional customized section ordering.

    Returns:
        ContextPack with Markdown and JSON representations and metadata.
    """
    order = section_order or DEFAULT_SECTION_ORDER

    # Group items by section/type
    items_by_type: Dict[str, List[ScoredItem]] = {sec: [] for sec in order}
    other_items: List[ScoredItem] = []

    for item in compressed.items:
        itype = item.item.item_type
        if itype in items_by_type:
            items_by_type[itype].append(item)
        else:
            other_items.append(item)

    # Compute compression metadata
    comp_toks = compressed.total_tokens
    orig_toks = max(original_token_count, 1)
    ratio = round(comp_toks / orig_toks, 4)

    # Build Markdown
    md_lines: List[str] = [
        f"# {title}",
        "",
        "> **ContextBridge Metadata:** "
        f"Tokens: {comp_toks}/{compressed.token_budget} | "
        f"Original: {orig_toks} tokens | "
        f"Compression Ratio: {ratio:.1%} | "
        f"Retained Items: {len(compressed.items)}",
        "",
        "### Context for AI Assistant",
        "The following is a compressed summary of a project context. It preserves all critical goals, decisions, constraints, and current state. Use this to continue or assist with the task accurately.",
        "",
    ]

    json_sections: Dict[str, List[Dict[str, Any]]] = {}

    for sec_key in order:
        sec_items = items_by_type.get(sec_key, [])
        if not sec_items:
            continue

        sec_title = SECTION_TITLES.get(sec_key, sec_key.replace("_", " ").title())
        md_lines.append(f"## {sec_title}")
        sec_json_list: List[Dict[str, Any]] = []

        for item in sec_items:
            md_lines.append(f"- {item.item.text}")

            superseded = item.item.metadata.get("superseded_notes", [])
            for note in superseded:
                md_lines.append(f"  - *(Note: {note})*")

            sec_json_list.append({
                "id": item.item.id,
                "text": item.item.text,
                "score": item.score,
                "source_turns": item.item.source_turn_indices,
                "metadata": item.item.metadata,
                "explanation": item.explanation,
            })

        md_lines.append("")
        json_sections[sec_key] = sec_json_list

    # Include other items if any
    if other_items:
        md_lines.append("## Additional Context")
        other_json_list: List[Dict[str, Any]] = []
        for item in other_items:
            md_lines.append(f"- {item.item.text}")
            other_json_list.append({
                "id": item.item.id,
                "text": item.item.text,
                "score": item.score,
                "source_turns": item.item.source_turn_indices,
            })
        md_lines.append("")
        json_sections["other"] = other_json_list

    markdown_output = "\n".join(md_lines).strip()

    structured_data = {
        "metadata": {
            "token_count": comp_toks,
            "token_budget": compressed.token_budget,
            "original_tokens": orig_toks,
            "compression_ratio": ratio,
            "items_count": len(compressed.items),
        },
        "sections": json_sections,
    }

    return ContextPack(
        markdown=markdown_output,
        data=structured_data,
        token_count=comp_toks,
        token_budget=compressed.token_budget,
        original_tokens=orig_toks,
        compression_ratio=ratio,
    )
