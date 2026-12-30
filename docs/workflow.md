# ContextBridge — Planned Workflow

> **Status:** This is a planning document. **No stage described here is implemented yet.** Implementation status is tracked only in `progress.md`.

ContextBridge is **task-preserving context compression**, not ordinary summarization. Every stage below exists to help preserve task-critical information under a fixed token budget.

## Overview

```
1 Conversation Input
→ 2 Parsing
→ 3 Preprocessing
→ 4 Semantic Representation
→ 5 Topic Segmentation
→ 6 Information Extraction
→ 7 Importance Scoring
→ 8 Redundancy Detection
→ 9 Token-Budget Compression
→ 10 Context Pack Generation
→ 11 Baseline Comparison
→ 12 Evaluation
→ 13 Downstream LLM Continuation Test
→ 14 Final UI
```

## Mapping to Roadmap Stages in `progress.md`

The roadmap has a Stage 0 (foundation) and a final integration stage, so numbering differs from the workflow steps below.

| Workflow step | Roadmap stage |
|---|---|
| (documentation and setup) | Stage 0 — Project Foundation |
| 1 Conversation input, 2 Parsing | Stage 1 — Conversation Parser |
| 3 Preprocessing | Stage 2 — Preprocessing |
| 4 Semantic representation | Stage 3 — Semantic Representation |
| 5 Topic segmentation | Stage 4 — Topic Segmentation |
| 6 Information extraction | Stage 5 — Information Extraction |
| 7 Importance scoring | Stage 6 — Importance Scoring |
| 8 Redundancy detection | Stage 7 — Redundancy Detection |
| 9 Token-budget compression | Stage 8 — Token-Budget Compression |
| 10 Context pack generation | Stage 9 — Context Pack Generation |
| 11 Baseline comparison | Stage 10 — Baseline Implementations |
| 12 Evaluation | Stage 11 — Evaluation Framework |
| 13 Downstream continuation test | Stage 12 — Downstream LLM Continuation Test |
| 14 Final UI | Stage 13 — Streamlit UI |
| (whole system) | Stage 14 — Integration, Testing and Documentation |

---

## 1. Conversation Input

- **Purpose:** Accept a long AI conversation in a supported raw form and a target token budget.
- **Expected input:** Raw conversation text or file (for example plain text transcript or JSON export), plus configuration such as the token budget.
- **Expected output:** The unmodified raw conversation and validated configuration, passed to the parser.
- **Relationship to next stage:** Supplies the raw material that Parsing converts into structured turns. Input handling is kept separate from parsing so new input formats can be added without touching later stages.

## 2. Parsing

- **Purpose:** Convert the raw conversation into a structured, ordered list of turns with roles and metadata.
- **Expected input:** Raw conversation from stage 1.
- **Expected output:** A list of turn objects, each with at minimum: turn index, role (user/assistant/system), and text. Code blocks and other special content are identified and preserved.
- **Relationship to next stage:** Preprocessing operates on these turns. Stable turn indices allow every later decision to be traced back to its source.

## 3. Preprocessing

- **Purpose:** Clean and normalize turn text without destroying task-critical content.
- **Expected input:** Structured turns from stage 2.
- **Expected output:** Normalized turns with sentence boundaries, tokens and, where useful, protected spans (code, file names, identifiers, numbers) retained. Original text remains recoverable.
- **Relationship to next stage:** Provides clean sentence- and token-level units for embedding and later extraction. Care is required so that identifiers and technical strings are not corrupted.

## 4. Semantic Representation

- **Purpose:** Represent turns or sentences as vectors so meaning can be compared (for topic boundaries, importance and redundancy).
- **Expected input:** Preprocessed turns/sentences from stage 3.
- **Expected output:** An embedding for each unit, stored with its source turn index.
- **Relationship to next stage:** Topic segmentation uses embedding similarity to find topic shifts. The same representations are reused later for importance scoring and redundancy detection.

## 5. Topic Segmentation

- **Purpose:** Divide the conversation into coherent topic segments so information can be organized and extracted per topic.
- **Expected input:** Ordered embeddings and turns from stage 4.
- **Expected output:** A list of segments, each with start/end turn indices and optionally a short label.
- **Relationship to next stage:** Information extraction runs within and across segments. Segments also help ensure that compression does not drop an entire topic that is still relevant to the current task.

## 6. Information Extraction

- **Purpose:** Identify and type the task-critical items in the conversation.
- **Expected input:** Segmented, preprocessed conversation.
- **Expected output:** A collection of typed items, each linked to its source turn(s): goals, requirements, important entities, technical decisions, constraints, completed tasks, current task/state, unresolved issues, dependencies and next actions.
- **Relationship to next stage:** These typed candidate items are what Importance Scoring ranks. Extraction favors recall; selection happens later.

## 7. Importance Scoring

- **Purpose:** Estimate how necessary each extracted item is for continuing the task.
- **Expected input:** Typed items from stage 6, with embeddings and position/segment information.
- **Expected output:** Each item annotated with an importance score and the factors that produced it (for example type, recency, mention frequency, status).
- **Relationship to next stage:** Scores tell the redundancy step which of several similar items to keep, and later tell the compressor what to keep under the budget. Scoring must remain explainable.

## 8. Redundancy Detection

- **Purpose:** Find items that repeat or overlap so budget is not wasted on duplicates, while keeping the most informative or most recent version.
- **Expected input:** Scored items from stage 7 and their embeddings.
- **Expected output:** Items grouped or merged into redundancy clusters, with a designated representative per cluster and a record of what was merged.
- **Relationship to next stage:** Reduces the candidate pool so the budget compressor selects from distinct information. Superseded information (for example an earlier decision later revised) must be handled deliberately, not simply merged.

## 9. Token-Budget Compression

- **Purpose:** Select and, if needed, shorten content so the output fits a fixed token budget while maximizing retained task-critical information.
- **Expected input:** Deduplicated, scored items plus the token budget and a tokenizer specified in configuration.
- **Expected output:** A selected set of items (possibly condensed) whose total token count does not exceed the budget, with a log of what was kept, shortened or dropped and why.
- **Relationship to next stage:** Provides the final content from which the context pack is rendered. Section minimums (for example always keeping current state and constraints) are defined in configuration.

## 10. Context Pack Generation

- **Purpose:** Render the selected content as a structured context pack that another LLM can use to continue the task.
- **Expected input:** Budget-compliant selection from stage 9.
- **Expected output:** A structured document (for example Markdown and/or JSON) with typed sections such as goals, requirements, decisions, constraints, completed work, current state, open issues, dependencies and next actions, plus metadata (token count, compression ratio).
- **Relationship to next stage:** This is ContextBridge's output and the object evaluated and compared against baselines.

## 11. Baseline Comparison

- **Purpose:** Produce comparison outputs under the same token budget so ContextBridge can be judged fairly.
- **Expected input:** The same original conversation and token budget used for ContextBridge.
- **Expected output:** (a) a conventional LLM summary and (b) an extractive compression, each constrained to the same budget.
- **Relationship to next stage:** The evaluation framework scores all three outputs with identical metrics.

## 12. Evaluation

- **Purpose:** Measure how well each method preserves task-critical information.
- **Expected input:** Original conversations, reference annotations of critical information, and outputs from the three methods.
- **Expected output:** Metric results per conversation and in aggregate: compression ratio, entity retention, decision retention, constraint retention, task-state retention and open-issue retention.
- **Relationship to next stage:** Retention metrics show what is preserved; the continuation test checks whether that preserved information is actually sufficient to do the work.

## 13. Downstream LLM Continuation Test

- **Purpose:** Test whether an LLM given only the compressed context can correctly continue the task.
- **Expected input:** Each method's compressed output, plus a defined continuation task or question set for each conversation.
- **Expected output:** Continuation success scores per method, with the responses kept for inspection.
- **Relationship to next stage:** Results complete the evidence used to answer the core research question and are shown in the UI.

## 14. Final UI

- **Purpose:** Provide a simple Streamlit interface to load a conversation, set a budget, view the context pack and compare methods.
- **Expected input:** A conversation and settings from the user; outputs from previous stages.
- **Expected output:** An interactive view of the context pack, the baselines, and evaluation results.
- **Relationship to next stage:** This is the final stage. It wraps the tested pipeline and must not contain core logic. Integration testing and final documentation follow (roadmap Stage 14).