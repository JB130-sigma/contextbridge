"""Downstream LLM continuation test harness for ContextBridge.

Evaluates whether compressed context from different methods (ContextBridge,
Extractive Baseline, LLM Summary Baseline) enables an LLM to accurately
continue a task, score adherence to expected criteria, and save responses.
"""

from dataclasses import dataclass, field
import re
from typing import Any, Callable, Dict, List, Optional


@dataclass
class ContinuationTask:
    """A downstream task or question prompt with verification criteria."""

    task_id: str
    instruction: str
    expected_criteria: List[str] = field(default_factory=list)


@dataclass
class ContinuationResult:
    """Outcome of running downstream continuation on compressed context."""

    method_name: str
    prompt: str
    response: str
    score: float
    success: bool
    criteria_results: Dict[str, bool] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


def _default_context_qa(prompt: str) -> str:
    """Simulated free/local response generator that answers using context evidence."""
    lower_p = prompt.lower()
    answers: List[str] = []

    # Check for next step mentions in context
    if "next" in lower_p or "action" in lower_p or "step" in lower_p:
        m = re.search(r"(?:next actions?|next step|next:)\s*[\-\:]?\s*([^\n\.]+)", prompt, re.I)
        if m:
            answers.append(f"The next action is to {m.group(1).strip()}.")

    # Check for constraint mentions in context
    if "constraint" in lower_p or "limit" in lower_p or "require" in lower_p:
        m = re.search(r"(?:constraints?|must not|cannot)\s*[\-\:]?\s*([^\n\.]+)", prompt, re.I)
        if m:
            answers.append(f"We must adhere to the constraint: {m.group(1).strip()}.")

    # Check for decision / tool mentions in context
    if "decision" in lower_p or "use" in lower_p or "tool" in lower_p:
        m = re.search(r"(?:technical decisions?|decided to|let's use)\s*[\-\:]?\s*([^\n\.]+)", prompt, re.I)
        if m:
            answers.append(f"The agreed decision is: {m.group(1).strip()}.")

    if not answers:
        return "Based on the provided context, insufficient detail was retained to answer the question."

    return " ".join(answers)


class ContinuationHarness:
    """Test harness to run downstream task continuation on compressed context."""

    def __init__(self, llm_fn: Optional[Callable[[str], str]] = None) -> None:
        self.llm_fn = llm_fn or _default_context_qa

    def build_prompt(self, compressed_context: str, instruction: str) -> str:
        """Compose the full continuation prompt with context and instruction."""
        return (
            "You are an AI assistant continuing a software engineering task.\n"
            "Here is the context preserved from the conversation so far:\n"
            "--- BEGIN CONTEXT ---\n"
            f"{compressed_context.strip()}\n"
            "--- END CONTEXT ---\n\n"
            f"Instruction: {instruction.strip()}\n\n"
            "Response:"
        )

    def evaluate_response(
        self, response: str, criteria: List[str]
    ) -> tuple[float, bool, Dict[str, bool]]:
        """Score how many required criteria are met in the model response."""
        if not criteria:
            return 1.0, True, {}

        results: Dict[str, bool] = {}
        hits = 0

        for crit in criteria:
            crit_words = re.findall(r"\b[a-zA-Z0-9_\-]{3,}\b", crit.lower())
            if not crit_words:
                results[crit] = False
                continue

            matches = sum(1 for w in crit_words if w in response.lower())
            # Criterion satisfied if at least 70% of key words appear in response
            is_met = (matches / len(crit_words)) >= 0.70
            results[crit] = is_met
            if is_met:
                hits += 1

        score = round(hits / len(criteria), 4)
        success = score >= 0.70
        return score, success, results

    def run_test(
        self,
        compressed_context: str,
        task: ContinuationTask,
        method_name: str = "method",
    ) -> ContinuationResult:
        """Run single continuation test and score the response."""
        prompt = self.build_prompt(compressed_context, task.instruction)
        response = self.llm_fn(prompt)
        score, success, crit_results = self.evaluate_response(response, task.expected_criteria)

        return ContinuationResult(
            method_name=method_name,
            prompt=prompt,
            response=response,
            score=score,
            success=success,
            criteria_results=crit_results,
            metadata={"task_id": task.task_id},
        )

    def compare_methods(
        self,
        outputs: Dict[str, str],
        task: ContinuationTask,
    ) -> Dict[str, ContinuationResult]:
        """Run downstream continuation test across all methods with responses saved."""
        results: Dict[str, ContinuationResult] = {}
        for method_name, context_text in outputs.items():
            results[method_name] = self.run_test(
                compressed_context=context_text,
                task=task,
                method_name=method_name,
            )
        return results
