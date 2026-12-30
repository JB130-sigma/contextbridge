"""Looping Prompt Converter module for ContextBridge.

Transforms arbitrary task prompts into robust, self-iterating autonomous loops.
Generates:
1. Target Objective & Scope
2. Auto-extracted Editable Success Checklist
3. Phased Step Plan
4. Protocol Loop: Plan -> Execute -> Verify -> Log -> Decide
5. Max Iterations Cap & Stop Conditions
6. Per-Iteration Structured Log Format
7. Self-Critique Evaluation Rubric
8. "Ask user when blocked, don't guess" rule enforcement.

Supports offline heuristic generation with strictness and style controls.
"""

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Dict, List, Optional


@dataclass
class LoopConfig:
    """Configuration options for looping prompt compilation."""

    max_iterations: int = 5
    strictness: str = "balanced"  # "strict", "balanced", "permissive"
    style: str = "detailed"        # "concise", "detailed"


@dataclass
class LoopPromptResult:
    """The generated self-iterating looping prompt and structured metadata."""

    markdown: str
    objective: str
    checklist: List[str]
    step_plan: List[str]
    max_iterations: int
    strictness: str
    style: str
    stop_conditions: List[str]
    self_critique_criteria: List[str]

    def to_dict(self) -> Dict[str, Any]:
        """Return dictionary representation."""
        return asdict(self)


def _extract_objective(text: str) -> str:
    """Extract a concise objective statement from the raw task text."""
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    if not lines:
        return "Complete the requested task."

    # Look for explicit objective/goal label
    for line in lines:
        match = re.search(r"^(?:Goal|Objective|Task|Prompt|Aim)\s*[:\-]\s*(.+)", line, re.I)
        if match:
            return match.group(1).strip()

    # Otherwise use first substantive line
    first_line = lines[0]
    first_line = re.sub(r"^(?:Please|Can you|I need you to|Your task is to)\s+", "", first_line, flags=re.I)
    return first_line[:150].strip()


def _extract_checklist_items(text: str) -> List[str]:
    """Auto-extract concrete actionable deliverables and success criteria."""
    items: List[str] = []
    lines = text.split("\n")

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        # Look for bullet points or numbered lists
        match = re.match(r"^(?:[-*•]|\d+\.|\-\s*\[\s*[xX ]\s*\])\s*(.+)", stripped)
        if match:
            item_text = match.group(1).strip()
            if len(item_text.split()) >= 3:
                items.append(item_text)
            continue

        # Look for action verbs at start of sentence
        verb_match = re.search(
            r"\b(build|implement|create|refactor|test|verify|fix|deploy|ensure|add|migrate|write)\s+([^.!?\n]{10,80})",
            stripped,
            re.I,
        )
        if verb_match and not any(verb_match.group(0).lower() in it.lower() for it in items):
            items.append(f"{verb_match.group(1).capitalize()} {verb_match.group(2).strip()}")

    # If no items found, synthesize sensible defaults from objective
    if not items:
        obj = _extract_objective(text)
        items = [
            f"Analyze requirements for: {obj}",
            "Implement core logic and interfaces",
            "Verify edge cases and run automated tests",
            "Document usage instructions and verify output completeness",
        ]

    # Limit to top 8 items for cognitive clarity
    return items[:8]


def _build_step_plan(checklist: List[str]) -> List[str]:
    """Synthesize a phased sequential step plan from checklist items."""
    plan = [
        "Phase 1 (Discovery & Setup): Inspect environment, dependencies, and inspect active state.",
    ]
    if checklist:
        impl_steps = "; ".join(checklist[:3])
        plan.append(f"Phase 2 (Implementation): Work through criteria: {impl_steps}.")
        if len(checklist) > 3:
            adv_steps = "; ".join(checklist[3:6])
            plan.append(f"Phase 3 (Refinement): Complete secondary criteria: {adv_steps}.")
    else:
        plan.append("Phase 2 (Implementation): Execute core logic.")

    plan.append("Phase 4 (Verification & Completion): Test all components, verify zero regressions, log final status.")
    return plan


def convert_to_looping_prompt(task_text: str, config: Optional[LoopConfig] = None) -> LoopPromptResult:
    """Convert an arbitrary task prompt into an autonomous self-iterating looping prompt."""
    cfg = config or LoopConfig()
    clean_task = task_text.strip()
    objective = _extract_objective(clean_task)
    checklist = _extract_checklist_items(clean_task)
    step_plan = _build_step_plan(checklist)

    # Strictness policy configurations
    if cfg.strictness == "strict":
        strictness_text = (
            "- **Strict Verification Required:** Every completed item must be proven with concrete evidence "
            "(test pass, command output, or verified diff) before marking checked. Never mark an item done based on assumption.\n"
            "- **Zero Guesswork:** If an unexpected error, missing dependency, or specification ambiguity occurs, "
            "immediately STOP the loop and ask the user for clarification. Do NOT guess parameters or invent fallbacks."
        )
    elif cfg.strictness == "permissive":
        strictness_text = (
            "- **Permissive Iteration:** Prioritize progress across iterations. If a non-blocking item encounters friction, "
            "log it as a blocker and proceed with independent tasks. Request user input only if completely blocked."
        )
    else:  # balanced
        strictness_text = (
            "- **Balanced Verification:** Verify each item against stated acceptance criteria. Log deviations transparently.\n"
            "- **Human-in-the-Loop:** If blocked on critical missing information, pause and request guidance rather than guessing."
        )

    stop_conditions = [
        "1. All success criteria checklist items are verified complete [x].",
        f"2. The loop reaches the maximum iteration cap ({cfg.max_iterations} iterations).",
        "3. An unrecoverable blocker or conflicting instruction requires human decision.",
    ]

    self_critique_criteria = [
        "- Does the latest iteration directly advance the primary objective without regressions?",
        "- Are all modified files/components verified to work without hallucinations?",
        "- Has every assumption been backed by source facts or verified execution?",
        "- Is the next planned action unambiguous and bounded in scope?",
    ]

    iteration_log_template = """```markdown
### ITERATION LOG [Iteration X / {max_iters}]
- **Plan for this iteration:** [What specific checklist item was tackled]
- **Actions executed:** [Exact files touched, commands run, or logic written]
- **Verification outcome:** [Evidence: test output, assertion results, or diff check]
- **Current Blockers:** [None | Specific issue encountered]
- **Checklist progress:** [X / Y items complete]
- **Decision:** [CONTINUE to Iteration X+1 | STOP - Objective Complete | STOP - Blocked on User]
```""".format(max_iters=cfg.max_iterations)

    # Build Markdown Prompt
    if cfg.style == "concise":
        md = f"""# AUTONOMOUS TASK LOOP: {objective}

## OBJECTIVE
{objective}

## SUCCESS CHECKLIST
""" + "\n".join(f"- [ ] {item}" for item in checklist) + f"""

## PROTOCOL: PLAN -> EXECUTE -> VERIFY -> LOG -> DECIDE
1. **PLAN:** Pick the next unchecked item from the checklist.
2. **EXECUTE:** Implement the necessary changes.
3. **VERIFY:** Verify changes against acceptance criteria.
4. **LOG:** Output the iteration log below.
5. **DECIDE:** If all items checked, STOP. If iteration cap reached ({cfg.max_iterations}), STOP. Else repeat.

## STRICTNESS & HUMAN INTERVENTION
{strictness_text}
- When blocked or unsure, ASK THE USER. Do not guess.

## ITERATION LOG FORMAT
{iteration_log_template}
"""
    else:  # detailed
        md = f"""# AUTONOMOUS TASK LOOP: {objective}

> **ContextBridge Self-Iteration Protocol:** Execute this task in an iterative feedback loop.
> Maximum Iterations: **{cfg.max_iterations}** | Strictness: **{cfg.strictness.capitalize()}** | Style: **{cfg.style.capitalize()}**

---

## 1. PRIMARY OBJECTIVE
{objective}

---

## 2. SUCCESS CRITERIA CHECKLIST
Edit or check off items as they are definitively completed:
""" + "\n".join(f"- [ ] {item}" for item in checklist) + f"""

---

## 3. PHASED STEP PLAN
""" + "\n".join(f"{i+1}. {step}" for i, step in enumerate(step_plan)) + f"""

---

## 4. EXECUTION PROTOCOL (Plan -> Execute -> Verify -> Log -> Decide)
On every cycle, you must follow this 5-stage loop without skipping steps:

1. **PLAN:** Select the single highest-priority unchecked item from the Success Criteria Checklist.
2. **EXECUTE:** Make the concrete modifications, write the required code, or execute the specified task.
3. **VERIFY:** Rigorously validate the execution outcome. Run tests, verify file existence, or check syntax.
4. **LOG:** Record a structured status report using the Iteration Log template below.
5. **DECIDE:** Determine whether to continue, stop, or escalate:
   - If ALL checklist items are verified complete -> **STOP (Success)**.
   - If current iteration == {cfg.max_iterations} -> **STOP (Max Iterations Reached)**.
   - If blocked or missing crucial user input -> **STOP (Ask User)**.
   - Otherwise -> **CONTINUE to next iteration**.

---

## 5. SELF-CRITIQUE RUBRIC
Before concluding each cycle, review these 4 questions:
""" + "\n".join(self_critique_criteria) + f"""

---

## 6. STRICTNESS & GUARDRAILS
{strictness_text}
- **Golden Rule:** Ask the user when blocked. Do not invent facts, paths, or credentials.

---

## 7. STOP CONDITIONS
""" + "\n".join(stop_conditions) + f"""

---

## 8. REQUIRED PER-ITERATION LOG FORMAT
At the conclusion of each loop iteration, append this exact log block:

{iteration_log_template}
"""

    return LoopPromptResult(
        markdown=md.strip(),
        objective=objective,
        checklist=checklist,
        step_plan=step_plan,
        max_iterations=cfg.max_iterations,
        strictness=cfg.strictness,
        style=cfg.style,
        stop_conditions=stop_conditions,
        self_critique_criteria=self_critique_criteria,
    )
