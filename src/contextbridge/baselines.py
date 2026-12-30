"""Baseline compression implementations for ContextBridge.

Provides budget-constrained comparison baselines:
1. Extractive compression baseline (salience-based sentence extraction)
2. Conventional LLM summarization baseline (narrative prose summarization)
"""

from collections import Counter
from dataclasses import dataclass, field
import re
from typing import Any, Callable, Dict, List, Optional
from contextbridge.compressor import count_tokens
from contextbridge.parser import Turn


@dataclass
class BaselineResult:
    """Output from a baseline compression method under a fixed token budget."""

    method_name: str
    text: str
    token_count: int
    token_budget: int
    metadata: Dict[str, Any] = field(default_factory=dict)


class ExtractiveBaseline:
    """Extractive compression baseline selecting salient sentences within budget."""

    def __init__(self, tokenizer_fn: Callable[[str], int] = count_tokens) -> None:
        self.tokenizer_fn = tokenizer_fn

    def compress(self, turns: List[Turn], budget: int) -> BaselineResult:
        """Extract central sentences ordered chronologically up to token budget."""
        if not turns or budget <= 0:
            return BaselineResult(
                method_name="extractive",
                text="",
                token_count=0,
                token_budget=budget,
                metadata={"selected_sentences": 0},
            )

        # 1. Gather all sentences across turns
        sentences: List[tuple[int, str]] = []  # (turn_idx, sent_text)
        for t in turns:
            sents = re.split(r"(?<=[.!?])\s+", t.text.strip())
            for s in sents:
                clean_s = s.strip()
                if clean_s:
                    sentences.append((t.index, clean_s))

        if not sentences:
            return BaselineResult(
                method_name="extractive",
                text="",
                token_count=0,
                token_budget=budget,
                metadata={"selected_sentences": 0},
            )

        # 2. Score sentences by word frequency centrality
        words = re.findall(r"\b[a-zA-Z]{3,}\b", " ".join(s for _, s in sentences).lower())
        word_freq = Counter(words)

        scored_sents: List[tuple[float, int, str]] = []
        for orig_pos, (t_idx, s_text) in enumerate(sentences):
            s_words = re.findall(r"\b[a-zA-Z]{3,}\b", s_text.lower())
            if s_words:
                raw_score = sum(word_freq[w] for w in s_words) / len(s_words)
            else:
                raw_score = 0.0
            # Slight recency bonus for later conversation turns
            score = raw_score * (1.0 + (t_idx / max(len(turns), 1)) * 0.2)
            scored_sents.append((score, orig_pos, s_text))

        # 3. Select top sentences by score that fit within budget
        scored_sents.sort(key=lambda x: x[0], reverse=True)
        selected_positions: List[int] = []
        accumulated_tokens = 0

        for _, orig_pos, s_text in scored_sents:
            tok_count = self.tokenizer_fn(s_text)
            if accumulated_tokens + tok_count <= budget:
                selected_positions.append(orig_pos)
                accumulated_tokens += tok_count

        # 4. Sort back into original conversation flow
        selected_positions.sort()
        selected_text = " ".join(sentences[pos][1] for pos in selected_positions)
        final_tokens = self.tokenizer_fn(selected_text)

        return BaselineResult(
            method_name="extractive",
            text=selected_text,
            token_count=final_tokens,
            token_budget=budget,
            metadata={"selected_sentences": len(selected_positions)},
        )


class LLMSummarizationBaseline:
    """Conventional narrative summarization baseline constrained to token budget."""

    def __init__(
        self,
        llm_fn: Optional[Callable[[str], str]] = None,
        tokenizer_fn: Callable[[str], int] = count_tokens,
    ) -> None:
        self.llm_fn = llm_fn
        self.tokenizer_fn = tokenizer_fn

    def _default_summarize(self, turns: List[Turn]) -> str:
        """Deterministic narrative summary fallback when no external LLM is plugged in."""
        user_topics: List[str] = []
        asst_actions: List[str] = []

        for t in turns:
            first_sent = re.split(r"(?<=[.!?])\s+", t.text.strip())[0].strip()
            if t.role == "user" and first_sent:
                user_topics.append(first_sent)
            elif t.role == "assistant" and first_sent:
                asst_actions.append(first_sent)

        parts = ["The conversation covered several key points."]
        if user_topics:
            parts.append(f"The user inquired about: {user_topics[0]}")
            if len(user_topics) > 1:
                parts.append(f"Later the user discussed: {user_topics[-1]}")
        if asst_actions:
            parts.append(f"The assistant noted: {asst_actions[0]}")
            if len(asst_actions) > 1:
                parts.append(f"The assistant concluded with: {asst_actions[-1]}")

        return " ".join(parts)

    def compress(self, turns: List[Turn], budget: int) -> BaselineResult:
        """Produce a conventional summary strictly fitting within token budget."""
        if not turns or budget <= 0:
            return BaselineResult(
                method_name="llm_summary",
                text="",
                token_count=0,
                token_budget=budget,
            )

        if self.llm_fn is not None:
            full_transcript = "\n".join(f"{t.role.capitalize()}: {t.text}" for t in turns)
            raw_summary = self.llm_fn(full_transcript)
        else:
            raw_summary = self._default_summarize(turns)

        # Enforce budget truncation
        words = raw_summary.split()
        truncated = raw_summary
        while self.tokenizer_fn(truncated) > budget and words:
            words.pop()
            truncated = " ".join(words) + "..."

        if not words:
            truncated = ""

        final_toks = self.tokenizer_fn(truncated)
        assert final_toks <= budget

        return BaselineResult(
            method_name="llm_summary",
            text=truncated,
            token_count=final_toks,
            token_budget=budget,
        )


def run_baselines(turns: List[Turn], budget: int) -> Dict[str, BaselineResult]:
    """Execute both extractive and LLM summarization baselines under the same budget."""
    extractive = ExtractiveBaseline().compress(turns, budget)
    llm_summary = LLMSummarizationBaseline().compress(turns, budget)

    return {
        "extractive": extractive,
        "llm_summary": llm_summary,
    }
