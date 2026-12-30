"""Docs Generator module for ContextBridge (M5).

Generates project documentation from handoff prompts or plain text corpora using
offline template filling. No LLM required — all content is extracted verbatim or
synthesised deterministically from the extracted entities, goals, decisions, and steps.

Generated Documents
-------------------
- README.md         : Purpose, setup, usage, key entities
- Architecture.md   : Decisions, constraints, components, tech stack
- Workflow.md       : Step-by-step process derived from open/completed tasks
- Agent_rules.md    : Anti-hallucination + task constraints (mirrors RULES FOR CONTINUING)
- progress.md       : Done / In Progress / Next / Blockers / Decisions / Last Updated
- (optional) Tasks.md      : Full task breakdown
- (optional) Decisions.md  : Full decision log

Design rules (per project brief):
- Anti-hallucination: no invented content — all text comes from extracted entities
- Offline-first: no API calls, pure template + extracted facts
- Verbatim key facts: names, paths, versions appear exactly as extracted
"""

import base64
import io
import re
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Union

from contextbridge.compressor import count_tokens
from contextbridge.facts import extract_key_facts_from_text
from contextbridge.parser import Turn, parse_transcript


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class DocGenResult:
    """Container for all generated documentation files."""

    readme: str = ""
    architecture: str = ""
    workflow: str = ""
    agent_rules: str = ""
    progress: str = ""
    tasks: str = ""       # optional; empty string → not included in ZIP
    decisions: str = ""   # optional; empty string → not included in ZIP

    def to_dict(self) -> Dict[str, str]:
        """Return a dict of filename → content for all non-empty docs."""
        out: Dict[str, str] = {}
        mapping = {
            "README.md": self.readme,
            "Architecture.md": self.architecture,
            "Workflow.md": self.workflow,
            "Agent_rules.md": self.agent_rules,
            "progress.md": self.progress,
        }
        if self.tasks:
            mapping["Tasks.md"] = self.tasks
        if self.decisions:
            mapping["Decisions.md"] = self.decisions
        return {k: v for k, v in mapping.items() if v}

    def to_zip_b64(self) -> str:
        """Return a base64-encoded ZIP archive of all non-empty documents."""
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for filename, content in self.to_dict().items():
                zf.writestr(filename, content)
        return base64.b64encode(buf.getvalue()).decode("utf-8")


# ---------------------------------------------------------------------------
# Extraction helpers (deterministic, verbatim only)
# ---------------------------------------------------------------------------


def _extract_section(markdown: str, header: str) -> List[str]:
    """Extract bullet items from a named ## section in a handoff markdown string."""
    items: List[str] = []
    # Find the header line (## GOAL, ## OPEN TASKS, etc.)
    pattern = re.compile(
        rf"##\s+{re.escape(header)}\s*\n(.*?)(?=\n##\s|\Z)", re.DOTALL | re.IGNORECASE
    )
    m = pattern.search(markdown)
    if not m:
        return items
    block = m.group(1)
    for line in block.splitlines():
        stripped = re.sub(r"^[-*\[\] xX]\s*", "", line.strip())
        if stripped and not stripped.startswith("*(No "):
            items.append(stripped)
    return items


def _extract_plain_section(markdown: str, header: str) -> str:
    """Return the raw text body of a named section from a handoff markdown."""
    pattern = re.compile(
        rf"##\s+{re.escape(header)}\s*\n(.*?)(?=\n##\s|\Z)", re.DOTALL | re.IGNORECASE
    )
    m = pattern.search(markdown)
    return m.group(1).strip() if m else ""


def _build_entity_bullets(facts: list, category: str) -> str:
    """Format a list of KeyFact objects of a given type as bullet markdown."""
    items = [f for f in facts if f.fact_type == category]
    if not items:
        return "- *(none detected)*"
    return "\n".join(f"- `{f.text}`" for f in items[:12])


def _today_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


# ---------------------------------------------------------------------------
# Individual document template builders
# ---------------------------------------------------------------------------


def _build_readme(
    goals: List[str],
    facts: list,
    open_tasks: List[str],
    completed_tasks: List[str],
    project_name: str,
) -> str:
    """Build README.md — purpose, overview, entities, and quick-start."""
    goal_block = "\n".join(f"- {g}" for g in goals) if goals else "- *(not specified)*"

    # Tech stack from tool and path facts
    stack_facts = [f for f in facts if f.fact_type in ("tool", "version")]
    stack_block = (
        "\n".join(f"- `{f.text}`" for f in stack_facts[:10])
        if stack_facts
        else "- *(auto-detected from context)*"
    )

    url_block = _build_entity_bullets(facts, "url")
    path_block = _build_entity_bullets(facts, "path")

    completed_block = (
        "\n".join(f"- {t}" for t in completed_tasks[:6])
        if completed_tasks
        else "- *(no completed tasks recorded)*"
    )
    next_block = (
        "\n".join(f"- [ ] {t}" for t in open_tasks[:6])
        if open_tasks
        else "- [ ] *(see progress.md for details)*"
    )

    return f"""# {project_name}

> **Generated by ContextBridge** — content extracted verbatim from the project corpus.
> Edit any section marked *(not specified)* to add missing details.

## Overview

### Goals
{goal_block}

## Tech Stack
{stack_block}

## Key Resources
### URLs & Endpoints
{url_block}

### Files & Paths
{path_block}

## Progress Summary
### Completed
{completed_block}

### Next Steps
{next_block}

---
*Last updated: {_today_utc()}*
"""


def _build_architecture(
    decisions: List[str],
    constraints: List[str],
    facts: list,
    goals: List[str],
) -> str:
    """Build Architecture.md — decisions, constraints, and tech-stack rationale."""
    dec_block = (
        "\n".join(f"- {d}" for d in decisions)
        if decisions
        else "- *(no architectural decisions extracted)*"
    )
    con_block = (
        "\n".join(f"- {c}" for c in constraints)
        if constraints
        else "- *(no constraints extracted)*"
    )
    tool_block = _build_entity_bullets(facts, "tool")
    cmd_block = _build_entity_bullets(facts, "command")
    version_block = _build_entity_bullets(facts, "version")

    return f"""# Architecture

> **ContextBridge note:** All decisions and constraints are reproduced verbatim from the corpus.
> Do not remove existing items without updating progress.md.

## Goals
{chr(10).join(f"- {g}" for g in goals) if goals else "- *(see README)*"}

## Architectural Decisions
{dec_block}

## Constraints
{con_block}

## Technology Stack
### Tools & Frameworks
{tool_block}

### CLI Commands
{cmd_block}

### Versions
{version_block}

---
*Last updated: {_today_utc()}*
"""


def _build_workflow(
    open_tasks: List[str],
    completed_tasks: List[str],
    current_states: List[str],
    facts: list,
) -> str:
    """Build Workflow.md — a phased step plan derived from tasks and current state."""
    done_block = (
        "\n".join(f"1. ✅ {t}" for t in completed_tasks)
        if completed_tasks
        else "1. *(no completed steps recorded)*"
    )
    in_progress_block = (
        "\n".join(f"1. 🔄 {s}" for s in current_states)
        if current_states
        else "1. *(not specified)*"
    )
    next_block = (
        "\n".join(f"1. [ ] {t}" for t in open_tasks)
        if open_tasks
        else "1. [ ] *(see Open Tasks in progress.md)*"
    )
    cmd_block = _build_entity_bullets(facts, "command")

    return f"""# Workflow

> **ContextBridge note:** Steps are ordered as extracted from the session corpus.
> Reorder or annotate each step as work progresses.

## Phase 1 — Completed Steps
{done_block}

## Phase 2 — In Progress
{in_progress_block}

## Phase 3 — Next Steps
{next_block}

## Reference Commands
{cmd_block}

---
*Last updated: {_today_utc()}*
"""


def _build_agent_rules(
    constraints: List[str],
    goals: List[str],
    facts: list,
) -> str:
    """Build Agent_rules.md — anti-hallucination + project-specific constraints."""
    # Fixed rules (mirrors RULES FOR CONTINUING from handoff.py)
    fixed_rules = [
        "Rely strictly on the facts, decisions, and constraints in this document. Never invent or extrapolate.",
        "If requested information is missing, respond with 'not in context' instead of guessing.",
        "Quote all KEY FACTS (paths, commands, versions, URLs, variables) exactly as written.",
        "Confirm your understanding of the current task in 3 lines or fewer before proceeding.",
        "Pause and ask the user for clarification when a conflict or ambiguity arises.",
    ]
    fixed_block = "\n".join(f"{i+1}. {r}" for i, r in enumerate(fixed_rules))

    # Project-specific constraints from corpus
    proj_block = (
        "\n".join(f"- {c}" for c in constraints)
        if constraints
        else "- *(no project-specific constraints extracted — defer to fixed rules above)*"
    )

    # Verbatim key facts for grounding
    kf_block = _build_entity_bullets(facts, "path")
    cmd_block = _build_entity_bullets(facts, "command")
    ver_block = _build_entity_bullets(facts, "version")

    return f"""# Agent Rules

> **Critical:** An AI agent working on this project must follow ALL rules below.
> These are non-negotiable. Breaking a rule invalidates the output.

## Fixed Anti-Hallucination Rules
{fixed_block}

## Project-Specific Constraints
{proj_block}

## Verified Key Facts (Verbatim — Quote Exactly)
### File Paths
{kf_block}

### Commands
{cmd_block}

### Versions
{ver_block}

---
*Last updated: {_today_utc()}*
"""


def _build_progress(
    goals: List[str],
    completed_tasks: List[str],
    current_states: List[str],
    open_tasks: List[str],
    decisions: List[str],
    constraints: List[str],
) -> str:
    """Build progress.md — live status file (Done/In Progress/Next/Blockers/Decisions)."""
    done_block = (
        "\n".join(f"- {t}" for t in completed_tasks)
        if completed_tasks
        else "- *(none yet)*"
    )
    in_prog_block = (
        "\n".join(f"- {s}" for s in current_states)
        if current_states
        else "- *(none yet)*"
    )
    next_block = (
        "\n".join(f"- [ ] {t}" for t in open_tasks)
        if open_tasks
        else "- [ ] *(not specified)*"
    )
    dec_block = (
        "\n".join(f"- {d}" for d in decisions)
        if decisions
        else "- *(none recorded)*"
    )
    blocker_block = (
        "\n".join(f"- {c}" for c in constraints if any(
            kw in c.lower() for kw in ("block", "wait", "issue", "fail", "problem", "error")
        ))
        or "- *(none reported)*"
    )

    return f"""# Progress

## Done
{done_block}

## In Progress
{in_prog_block}

## Next
{next_block}

## Blockers
{blocker_block}

## Decisions
{dec_block}

## Last Updated
{_today_utc()}
"""


def _build_tasks(open_tasks: List[str], completed_tasks: List[str]) -> str:
    """Build optional Tasks.md — full task breakdown."""
    if not open_tasks and not completed_tasks:
        return ""

    open_block = (
        "\n".join(f"- [ ] {t}" for t in open_tasks)
        if open_tasks
        else "- [ ] *(none recorded)*"
    )
    done_block = (
        "\n".join(f"- [x] {t}" for t in completed_tasks)
        if completed_tasks
        else "- *(none)*"
    )

    return f"""# Tasks

## Open Tasks
{open_block}

## Completed Tasks
{done_block}

---
*Last updated: {_today_utc()}*
"""


def _build_decisions(decisions: List[str], constraints: List[str]) -> str:
    """Build optional Decisions.md — full decision log."""
    if not decisions and not constraints:
        return ""

    dec_block = (
        "\n".join(f"| {i+1} | {d} | {_today_utc()} |" for i, d in enumerate(decisions))
        if decisions
        else "| — | *(none recorded)* | — |"
    )
    con_block = (
        "\n".join(f"- {c}" for c in constraints)
        if constraints
        else "- *(none)*"
    )

    return f"""# Decisions Log

## Architectural & Design Decisions
| # | Decision | Date |
|---|----------|------|
{dec_block}

## Active Constraints
{con_block}

---
*Last updated: {_today_utc()}*
"""


# ---------------------------------------------------------------------------
# Parsing helpers for handoff markdown
# ---------------------------------------------------------------------------


def _parse_handoff_for_docs(handoff_markdown: str) -> Dict[str, Any]:
    """Parse a ContextBridge handoff markdown string into doc-generation inputs."""
    goals = _extract_section(handoff_markdown, "GOAL")
    open_tasks = _extract_section(handoff_markdown, "OPEN TASKS")
    decisions_raw = _extract_section(handoff_markdown, "DECISIONS & REASONS")
    # Split "decision (Reason: X)" into decision text only
    decisions = [re.sub(r"\s*\(Reason:.*?\)$", "", d).strip() for d in decisions_raw]
    constraints = [
        re.sub(r"^\*\(Constraint\)\s*", "", c).strip()
        for c in decisions_raw
        if "(Constraint)" in c
    ]

    # Parse CURRENT STATE section
    cs_raw = _extract_plain_section(handoff_markdown, "CURRENT STATE")
    completed_tasks: List[str] = []
    current_states: List[str] = []
    for line in cs_raw.splitlines():
        if line.startswith("**Done:**"):
            completed_tasks = [t.strip() for t in line[9:].split(";") if t.strip()]
        elif line.startswith("**In Progress:**"):
            current_states = [t.strip() for t in line[16:].split(";") if t.strip()]

    return {
        "goals": goals,
        "open_tasks": open_tasks,
        "decisions": decisions,
        "constraints": constraints,
        "completed_tasks": completed_tasks,
        "current_states": current_states,
    }


def _parse_plain_text_for_docs(text: str) -> Dict[str, Any]:
    """Heuristic extraction from plain text when no handoff is provided."""
    from contextbridge.extractor import extract_items_from_turns
    from contextbridge.preprocessor import preprocess_turns

    turns = parse_transcript(text)
    preprocessed = preprocess_turns(turns)
    items = extract_items_from_turns(preprocessed)

    def collect(itype: str) -> List[str]:
        return [it.text for it in items if it.item_type == itype]

    return {
        "goals": collect("goal"),
        "open_tasks": collect("open_task") + collect("next_action"),
        "decisions": collect("decision"),
        "constraints": collect("constraint"),
        "completed_tasks": collect("completed_task"),
        "current_states": collect("current_state") + collect("state"),
    }


# ---------------------------------------------------------------------------
# Main public API
# ---------------------------------------------------------------------------


def generate_docs(
    source_text: str,
    handoff_markdown: Optional[str] = None,
    include_tasks: bool = False,
    include_decisions: bool = False,
    project_name: str = "Project",
) -> DocGenResult:
    """Generate all project documentation files from corpus text and optional handoff.

    Strategy:
    1. If a handoff_markdown is provided, parse its structured sections (preferred,
       higher precision because the handoff pipeline already scored and selected items).
    2. Otherwise, run the extractor pipeline directly on source_text.
    3. Extract verbatim key facts (paths, versions, tools, commands) for the
       Architecture and Agent_rules files.

    Args:
        source_text:       Raw project context / chat transcript.
        handoff_markdown:  Optional ContextBridge handoff prompt (from /api/handoff).
        include_tasks:     If True, also generate Tasks.md.
        include_decisions: If True, also generate Decisions.md.
        project_name:      Project name for README title.

    Returns:
        DocGenResult with all generated documents as markdown strings.
    """
    # Prefer structured handoff parsing when available
    if handoff_markdown and handoff_markdown.strip():
        parsed = _parse_handoff_for_docs(handoff_markdown)
    else:
        parsed = _parse_plain_text_for_docs(source_text)

    # Extract verbatim key facts from raw source (guaranteed verbatim)
    facts = extract_key_facts_from_text(source_text)

    goals = parsed["goals"]
    open_tasks = parsed["open_tasks"]
    decisions = parsed["decisions"]
    constraints = parsed["constraints"]
    completed_tasks = parsed["completed_tasks"]
    current_states = parsed["current_states"]

    result = DocGenResult(
        readme=_build_readme(goals, facts, open_tasks, completed_tasks, project_name),
        architecture=_build_architecture(decisions, constraints, facts, goals),
        workflow=_build_workflow(open_tasks, completed_tasks, current_states, facts),
        agent_rules=_build_agent_rules(constraints, goals, facts),
        progress=_build_progress(goals, completed_tasks, current_states, open_tasks, decisions, constraints),
    )

    if include_tasks:
        result.tasks = _build_tasks(open_tasks, completed_tasks)

    if include_decisions:
        result.decisions = _build_decisions(decisions, constraints)

    return result


# ---------------------------------------------------------------------------
# Progress merge  (update without duplicates)
# ---------------------------------------------------------------------------


def _normalize_item(item: str) -> str:
    """Normalise a progress item for deduplication: iteratively strip common label
    prefixes, lowercase, and remove punctuation so semantic duplicates collapse.

    Examples that should match after normalisation:
    - "Status: completed user table schema migration"  → "user table schema migration"
    - "user table schema migration"                    → "user table schema migration"
    - "Decision: use Alembic"                          → "use alembic"
    - "Use Alembic for schema migrations."             → "use alembic for schema migrations"
    """
    PREFIX_RE = re.compile(
        r"(?i)^(status|completed|done|decision|next step|in progress|constraint|goal|task)\s*:?\s*"
    )
    cleaned = item.strip()
    # Iteratively strip prefixes (handles compound: "Status: completed X")
    while True:
        new = PREFIX_RE.sub("", cleaned).strip()
        if new == cleaned:
            break
        cleaned = new
    # Lowercase and remove non-alphanumeric (except spaces)
    return re.sub(r"[^a-z0-9 ]", "", cleaned.lower()).strip()


def _parse_progress_section(md: str, header: str) -> List[str]:
    """Extract bullet items from a named ## section in a progress.md string."""
    pattern = re.compile(
        rf"##\s+{re.escape(header)}\s*\n(.*?)(?=\n##\s|\Z)", re.DOTALL | re.IGNORECASE
    )
    m = pattern.search(md)
    if not m:
        return []
    items: List[str] = []
    for line in m.group(1).splitlines():
        cleaned = re.sub(r"^[-*\[\] xX✅🔄]\s*", "", line.strip())
        if cleaned and cleaned != "*(none yet)*" and cleaned != "*(none reported)*":
            items.append(cleaned)
    return items


def merge_progress(existing_md: str, new_chat_text: str) -> str:
    """Merge new session updates into an existing progress.md without duplicates.

    Extraction strategy:
    - Run the extractor over new_chat_text to find completed_task, open_task,
      decision, and current_state items.
    - Compare normalised strings against existing items in each section.
    - Append only genuinely new items; do not reorder existing entries.
    - Update the "Last Updated" date to today.

    Args:
        existing_md:    Current content of progress.md.
        new_chat_text:  New chat / corpus text to merge from.

    Returns:
        Updated progress.md as a markdown string.
    """
    new_parsed = _parse_plain_text_for_docs(new_chat_text)

    # Read existing sections
    ex_done = _parse_progress_section(existing_md, "Done")
    ex_in_prog = _parse_progress_section(existing_md, "In Progress")
    ex_next = _parse_progress_section(existing_md, "Next")
    ex_decisions = _parse_progress_section(existing_md, "Decisions")
    ex_blockers = _parse_progress_section(existing_md, "Blockers")

    # Normalise existing for dedup — checked per-section AND globally
    ex_done_norm = {_normalize_item(t) for t in ex_done}
    ex_in_prog_norm = {_normalize_item(t) for t in ex_in_prog}
    ex_next_norm = {_normalize_item(t) for t in ex_next}
    ex_decisions_norm = {_normalize_item(t) for t in ex_decisions}

    # Global set: anything already recorded in ANY section is not re-added elsewhere
    all_existing_norm = ex_done_norm | ex_in_prog_norm | ex_next_norm | ex_decisions_norm

    # Merge new completed tasks → Done (skip if already in any section)
    for t in new_parsed["completed_tasks"]:
        nt = _normalize_item(t)
        if nt not in all_existing_norm:
            ex_done.append(t)
            ex_done_norm.add(nt)
            all_existing_norm.add(nt)

    # Merge new in-progress states → In Progress (skip if already in any section)
    for s in new_parsed["current_states"]:
        ns = _normalize_item(s)
        if ns not in all_existing_norm:
            ex_in_prog.append(s)
            ex_in_prog_norm.add(ns)
            all_existing_norm.add(ns)

    # Merge new open tasks → Next (skip if already in any section)
    for t in new_parsed["open_tasks"]:
        nt = _normalize_item(t)
        if nt not in all_existing_norm:
            ex_next.append(t)
            ex_next_norm.add(nt)
            all_existing_norm.add(nt)

    # Merge new decisions (skip if already in any section)
    for d in new_parsed["decisions"]:
        nd = _normalize_item(d)
        if nd not in ex_decisions_norm and nd not in all_existing_norm:
            ex_decisions.append(d)
            ex_decisions_norm.add(nd)
            all_existing_norm.add(nd)


    # Rebuild progress.md
    def section(header: str, items: List[str], fmt: str = "- {i}") -> str:
        block = "\n".join(fmt.format(i=it) for it in items) if items else "- *(none yet)*"
        return f"## {header}\n{block}"

    return "\n\n".join([
        "# Progress",
        section("Done", ex_done),
        section("In Progress", ex_in_prog),
        section("Next", ex_next, "- [ ] {i}"),
        section("Blockers", ex_blockers),
        section("Decisions", ex_decisions),
        f"## Last Updated\n{_today_utc()}",
    ]) + "\n"
