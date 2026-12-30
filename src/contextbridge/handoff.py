"""Handoff Prompt Builder module for ContextBridge.

Converts conversation context and project corpora into compact, hallucination-safe
handoff prompts for continuation by a secondary LLM.

Structured Sections:
1. GOAL
2. CURRENT STATE (Done / In Progress / Last Step)
3. KEY FACTS (verbatim technical anchors, immune to budget drop)
4. DECISIONS & REASONS
5. OPEN TASKS
6. CODE/ARTIFACTS (latest version of each file/snippet only)
7. RECENT CONTEXT (last N turns verbatim)
8. RULES FOR CONTINUING (fixed instruction block)

Includes context window presets and warnings when utilization exceeds 30%.
"""

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional
from contextbridge.compressor import count_tokens
from contextbridge.facts import KeyFact, extract_key_facts
from contextbridge.parser import Turn, parse_transcript
from contextbridge.pipeline import run_pipeline


MODEL_CONTEXT_WINDOWS: Dict[str, int] = {
    # Version-free primary keys
    "claude": 200000,
    "gpt": 128000,
    "llama": 32768,
    "mistral": 8192,
    "local": 4096,
    # Backward-compatible aliases
    "claude-3-5-sonnet": 200000,
    "gpt-4o": 128000,
    "llama-3-32k": 32768,
    "mistral-8k": 8192,
    "local-ollama-4k": 4096,
}

MODEL_DISPLAY_LABELS: Dict[str, str] = {
    "claude": "Claude (200k)",
    "gpt": "GPT (128k)",
    "llama": "Llama (32k)",
    "mistral": "Mistral (8k)",
    "local": "Local / Small (4k)",
}

FIXED_RULES_FOR_CONTINUING = """## RULES FOR CONTINUING
1. Rely strictly on the facts, decisions, and constraints provided above; never invent or extrapolate.
2. If requested information is missing, respond with "not in context" instead of guessing.
3. Quote all KEY FACTS (paths, commands, versions, URLs, variables) exactly as written without altering syntax.
4. Confirm your understanding of the current task and state in 3 lines or fewer before continuing.
5. If a conflict or ambiguity arises, pause and ask the user for clarification rather than making assumptions."""


@dataclass
class HandoffResult:
    """The generated handoff prompt and associated metrics."""

    markdown: str
    handoff_tokens: int
    original_tokens: int
    tokens_saved: int
    percent_saved: float
    target_model: str
    context_window: int
    window_utilization: float
    warning: Optional[str]
    key_facts_count: int
    compression_ratio: float = 1.0
    trimmed_sections: List[str] = field(default_factory=list)
    sections: Dict[str, Any] = field(default_factory=dict)


def _deduplicate_code_artifacts(turns: List[Turn]) -> List[Dict[str, str]]:
    """Deduplicate code blocks across turns, keeping only the latest version per file or signature."""
    artifacts_by_key: Dict[str, Dict[str, str]] = {}

    for turn in turns:
        code_blocks = turn.metadata.get("code_blocks", [])
        for block in code_blocks:
            code = block.get("code", "").strip()
            lang = block.get("language", "text").strip().lower()

            # Attempt to determine filename from first line comment (e.g. # auth.py, // app.jsx)
            first_line = code.split("\n")[0] if code else ""
            file_match = re.search(r"(?:#|//|<!--|/\*)\s*([\w.\-/]+\.[a-zA-Z0-9]+)", first_line)
            if file_match:
                key = file_match.group(1).lower()
            else:
                # Key by language and first non-empty code signature
                key = f"{lang}_{first_line[:40].strip()}"

            # Latest turn overwrites earlier versions
            artifacts_by_key[key] = {
                "language": lang,
                "code": code,
                "turn_index": turn.index,
                "key": key,
            }

    return list(artifacts_by_key.values())


def build_handoff_prompt(
    turns: List[Turn],
    budget: int = 1500,
    target_model: str = "claude",
    recent_turns_count: int = 2,
    pipeline_result: Optional[Dict[str, Any]] = None,
) -> HandoffResult:
    """Build a compact, hallucination-safe handoff prompt strictly honoring non-droppable anchors.

    Budget Trimming Protocol:
    1. Mandatory Anchors (Immune to Budget Trimming):
       - KEY FACTS (verbatim)
       - RULES FOR CONTINUING (fixed instruction)
    2. Dynamic Sections (Trimmed by importance score if budget tight):
       - GOAL
       - CURRENT STATE (Done, In Progress, Last Step)
       - DECISIONS & REASONS
       - OPEN TASKS
       - CODE/ARTIFACTS (latest versions only)
       - RECENT CONTEXT (last N turns verbatim)
    """
    orig_text = " ".join(t.text for t in turns)
    orig_tokens = max(count_tokens(orig_text), 1)

    # 1. Extract Key Facts (Verbatim, non-droppable)
    facts = extract_key_facts(turns)

    # 2. Reuse pre-computed pipeline output when available to avoid double embedding work
    pipeline_res = pipeline_result if pipeline_result is not None else run_pipeline(turns=turns, budget=budget)
    context_pack_data = pipeline_res.get("context_pack", {}).get("sections", {})

    # Extract typed items from existing pipeline sections
    goals = [it["text"] for it in context_pack_data.get("goal", [])]
    current_states = [it["text"] for it in context_pack_data.get("current_state", [])] + [
        it["text"] for it in context_pack_data.get("state", [])
    ]
    completed_tasks = [it["text"] for it in context_pack_data.get("completed_task", [])]
    decisions = [
        f"{it['text']}" + (f" (Reason: {it['explanation']})" if it.get("explanation") else "")
        for it in context_pack_data.get("decision", [])
    ]
    constraints = [it["text"] for it in context_pack_data.get("constraint", [])]
    open_tasks = [it["text"] for it in context_pack_data.get("open_task", [])] + [
        it["text"] for it in context_pack_data.get("next_action", [])
    ]

    # 3. Deduplicate Code Artifacts (Latest versions only)
    latest_artifacts = _deduplicate_code_artifacts(turns)

    # 4. Extract Recent Context (Last N turns verbatim)
    recent_turns = turns[-recent_turns_count:] if len(turns) >= recent_turns_count else turns
    recent_context_lines = []
    for t in recent_turns:
        role_label = "User" if t.role == "user" else "Assistant"
        clean_text = t.text.strip()
        if clean_text:
            recent_context_lines.append(f"**{role_label}:** {clean_text}")

    # --- Construct Markdown Sections ---
    md_blocks: List[str] = [
        "# TASK HANDOFF PROMPT",
        "",
        "> **ContextBridge Handoff Protocol:** This prompt transfers active session context to LLM B.",
        "",
    ]

    # Section 1: GOAL
    if goals:
        md_blocks.append("## GOAL")
        for g in goals:
            md_blocks.append(f"- {g}")
        md_blocks.append("")

    # Section 2: CURRENT STATE
    md_blocks.append("## CURRENT STATE")
    if completed_tasks:
        md_blocks.append(f"**Done:** {'; '.join(completed_tasks[:3])}")
    if current_states:
        md_blocks.append(f"**In Progress:** {'; '.join(current_states[:3])}")
    if open_tasks:
        md_blocks.append(f"**Last Step / Active Focus:** {open_tasks[0]}")
    elif current_states:
        md_blocks.append(f"**Last Step / Active Focus:** {current_states[0]}")
    md_blocks.append("")

    # Section 3: KEY FACTS (Verbatim, immune to drop)
    md_blocks.append("## KEY FACTS (Verbatim)")
    if facts:
        # Group facts by subcategory for clear technical readability
        facts_by_type: Dict[str, List[str]] = {}
        for f in facts:
            facts_by_type.setdefault(f.fact_type, []).append(f.text)

        for ftype, flist in facts_by_type.items():
            label = ftype.capitalize()
            md_blocks.append(f"- **{label}:** {', '.join(flist[:8])}")
    else:
        md_blocks.append("- *(No specific technical constants or identifiers detected)*")
    md_blocks.append("")

    # Section 4: DECISIONS & REASONS
    if decisions or constraints:
        md_blocks.append("## DECISIONS & REASONS")
        for d in decisions:
            md_blocks.append(f"- {d}")
        for c in constraints:
            md_blocks.append(f"- *(Constraint)* {c}")
        md_blocks.append("")

    # Section 5: OPEN TASKS
    if open_tasks:
        md_blocks.append("## OPEN TASKS")
        for ot in open_tasks:
            md_blocks.append(f"- [ ] {ot}")
        md_blocks.append("")

    # Section 6: CODE / ARTIFACTS (Latest Version Only)
    if latest_artifacts:
        md_blocks.append("## CODE & ARTIFACTS (Latest Revisions)")
        for art in latest_artifacts[:3]:  # Top 3 latest artifacts
            code_body = art["code"]
            lang = art["language"]
            md_blocks.append(f"```{lang}\n{code_body}\n```")
        md_blocks.append("")

    # Section 7: RECENT CONTEXT (Last N turns verbatim)
    if recent_context_lines:
        md_blocks.append("## RECENT CONTEXT")
        md_blocks.extend(recent_context_lines)
        md_blocks.append("")

    # Section 8: RULES FOR CONTINUING (Fixed text, immune to drop)
    md_blocks.append(FIXED_RULES_FOR_CONTINUING)

    # --- Budget Management ---
    final_markdown = "\n".join(md_blocks).strip()
    handoff_toks = count_tokens(final_markdown)

    # If over budget, trim dynamic sections (Recent Context, Artifacts)
    # while strictly keeping KEY FACTS and RULES FOR CONTINUING
    trimmed_sections: List[str] = []
    if handoff_toks > budget:
        # Stepwise trimming: drop recent context first
        if "## RECENT CONTEXT" in final_markdown:
            rc_idx = final_markdown.find("## RECENT CONTEXT")
            rf_idx = final_markdown.find("## RULES FOR CONTINUING")
            if rc_idx != -1 and rf_idx != -1:
                final_markdown = (
                    final_markdown[:rc_idx].strip() + "\n\n" + final_markdown[rf_idx:].strip()
                )
                handoff_toks = count_tokens(final_markdown)
                trimmed_sections.append("Recent Context")

        # Drop large code blocks if still over budget
        if handoff_toks > budget and "## CODE & ARTIFACTS" in final_markdown:
            ca_idx = final_markdown.find("## CODE & ARTIFACTS")
            next_idx = final_markdown.find("## RULES FOR CONTINUING")
            if ca_idx != -1 and next_idx != -1:
                final_markdown = (
                    final_markdown[:ca_idx].strip() + "\n\n" + final_markdown[next_idx:].strip()
                )
                handoff_toks = count_tokens(final_markdown)
                trimmed_sections.append("Code & Artifacts")

    # Calculate token savings and target window utilization
    tokens_saved = max(orig_tokens - handoff_toks, 0)
    percent_saved = round((tokens_saved / orig_tokens) * 100, 1)
    compression_ratio = round(handoff_toks / orig_tokens, 3)

    window_size = MODEL_CONTEXT_WINDOWS.get(target_model, 200000)
    utilization = round((handoff_toks / window_size), 4)

    warning_msg = None
    if utilization > 0.30:
        warning_msg = (
            f"Warning: Handoff prompt occupies {utilization * 100:.1f}% of target context window "
            f"(target limit: {window_size} tokens). Recommended threshold is under 30%."
        )

    return HandoffResult(
        markdown=final_markdown,
        handoff_tokens=handoff_toks,
        original_tokens=orig_tokens,
        tokens_saved=tokens_saved,
        percent_saved=percent_saved,
        target_model=target_model,
        context_window=window_size,
        window_utilization=utilization,
        warning=warning_msg,
        key_facts_count=len(facts),
        compression_ratio=compression_ratio,
        trimmed_sections=trimmed_sections,
        sections={
            "goals": goals,
            "current_state": current_states,
            "completed_tasks": completed_tasks,
            "decisions": decisions,
            "constraints": constraints,
            "open_tasks": open_tasks,
            "facts_count": len(facts),
            "artifacts_count": len(latest_artifacts),
        },
    )
