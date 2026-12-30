# ContextBridge — Task-Preserving Context Compression for LLM Conversation Transfer

> **Status:** All 15 pipeline stages are **implemented and tested** (55 tests passing). See `progress.md` for per-stage details.

ContextBridge is about **task-preserving context compression**. It is **not** ordinary text summarization.

---

## 1. Problem Statement

Long AI conversations contain important goals, requirements, decisions, constraints, completed work, current state, unresolved issues and next actions. When a conversation becomes too long, two options exist, and both are poor:

- **Copy the entire conversation** into another LLM. This consumes too many tokens, may exceed the context window, and buries critical information in noise.
- **Use ordinary summarization.** This typically optimizes for readability and general gist, and may silently remove details required to continue the task correctly (for example a constraint stated once, a rejected approach, or the exact point where work stopped).

## 2. Motivation

People increasingly move work between LLM sessions and between different LLMs, because of context limits, cost, model switching or session resets. The information lost in that transfer is usually not the "main idea" of the conversation but the small task-critical details: an agreed technical decision, a hard constraint, an unresolved bug, the next action. A transfer method should be judged by whether the receiving LLM can **continue the task correctly**, not by how fluent the summary reads.

## 3. Objective

Design, build and evaluate a modular, explainable NLP system that compresses a long AI conversation into a smaller, structured **context pack** while preserving **task-critical information under a fixed token budget**.

## 4. Core Research Question

> **Can an importance-aware and structured conversation compression system preserve task-critical information better than conventional summarization under the same token budget?**

## 5. What ContextBridge Does

Given a long conversation, ContextBridge:

1. Parse the conversation into structured turns.
2. Clean and normalize the text.
3. Represent turns semantically.
4. Segment the conversation into topics.
5. Extract task-relevant information (goals, decisions, constraints, etc.).
6. Score each item by task importance.
7. Detect and remove redundancy.
8. Select and compress content to fit a fixed token budget.
9. Emit a **structured context pack** that another LLM can be given in place of the full conversation.

## 6. What Makes It Different from Ordinary Summarization

| Aspect | Ordinary summarization | ContextBridge |
|---|---|---|
| Goal | Short, readable gist | Preserve what is needed to *continue the task* |
| Output form | Free-form prose | Structured context pack with typed sections |
| Selection criterion | General salience | Task-critical importance score |
| Length control | Approximate | Fixed, enforced token budget |
| Redundancy handling | Implicit | Explicit detection step |
| Success measure | Fluency / overlap with reference | Retention of entities, decisions, constraints, state, open issues, and downstream continuation success |
| Explainability | Low | Each kept/dropped item can be traced to a score and a reason |

## 7. NLP Pipeline

```
Conversation Input
→ Parsing
→ Preprocessing
→ Semantic Representation
→ Topic Segmentation
→ Information Extraction
→ Importance Scoring
→ Redundancy Detection
→ Token-Budget Compression
→ Structured Context Pack
→ Evaluation
→ LLM Continuation Test
```

Each stage is described in `workflow.md`. All stages are implemented and tested.

## 8. Information That Must Be Preserved

- Goals
- Requirements
- Important entities
- Technical decisions
- Constraints
- Completed tasks
- Current task / state
- Unresolved issues
- Dependencies
- Next actions

## 9. Planned Evaluation

Three approaches will be compared under the **same token budget**:

1. **Conventional LLM summarization** (baseline)
2. **Extractive compression** (baseline)
3. **ContextBridge**

Planned metrics:

- Compression ratio
- Entity retention
- Decision retention
- Constraint retention
- Task-state retention
- Open-issue retention
- Downstream task continuation success

Evaluation is a core deliverable, not an optional extra. Details are in `workflow.md` (stages 11–13).

## 10. Technology Stack

Every component of ContextBridge is planned to use **free and open-source** software and models. No paid API is required anywhere in the pipeline, baselines, evaluation or UI. Paid APIs are avoided unless explicitly approved.

### Open-Source Tech Stack

| Component | Pipeline stage | Candidate open-source tools | License (typical) |
|---|---|---|---|
| Language / runtime | All | Python 3.10+ | PSF |
| Data handling | All | NumPy, pandas | BSD |
| Data models / validation | Parsing, context pack | Pydantic, `dataclasses` (stdlib), `json` (stdlib) | MIT / PSF |
| Configuration | All | YAML via PyYAML, or TOML via `tomllib` (stdlib) | MIT / PSF |
| Parsing | Conversation parser | Python stdlib (`re`, `json`, `pathlib`), optional `markdown-it-py` for code-block detection | PSF / MIT |
| Preprocessing / linguistic analysis | Preprocessing, extraction | spaCy (tokenization, sentence splitting, POS, dependency parse, NER) or NLTK | MIT / Apache 2.0 |
| Semantic representation | Embeddings | sentence-transformers with open models such as `all-MiniLM-L6-v2` (Apache 2.0) or BGE-small (MIT); Hugging Face Transformers as the underlying library | Apache 2.0 / MIT |
| Similarity search | Redundancy, scoring | scikit-learn (cosine similarity, clustering), optionally FAISS | BSD / MIT |
| Topic segmentation | Segmentation | Embedding-similarity boundary detection (TextTiling-style) implemented with NumPy / scikit-learn; optional HDBSCAN or scikit-learn clustering | BSD |
| Information extraction | Extraction | spaCy `Matcher` / `DependencyMatcher` rules, spaCy NER; optional small open LLM for typed extraction (see LLM row) | MIT |
| Importance scoring | Scoring | Transparent feature-based scoring (type, recency, frequency, status, centrality) using NumPy / scikit-learn; optional graph centrality with NetworkX | BSD |
| Redundancy detection | Redundancy | Embedding cosine similarity with threshold clustering (scikit-learn / SciPy); optional `rapidfuzz` for near-duplicate strings | BSD / MIT |
| Token counting / budgeting | Compression | Hugging Face `tokenizers` / Transformers tokenizers, or `tiktoken` for approximate counts; the tokenizer is set in configuration | Apache 2.0 / MIT |
| Budgeted selection | Compression | Greedy / knapsack-style selection implemented in Python (SciPy or OR-Tools available if needed) | BSD / Apache 2.0 |
| Context pack output | Context pack | Markdown and JSON generated with the stdlib; Jinja2 for templating | PSF / BSD |
| Extractive baseline | Baselines | TextRank / LexRank (for example `sumy` or `pytextrank`), or embedding-based sentence selection, trimmed to the budget | Apache 2.0 / MIT |
| LLM summarization baseline and continuation test | Baselines, continuation test | Locally run open-weight models via Ollama, `llama.cpp` or Hugging Face Transformers. Candidate models include Mistral 7B Instruct (Apache 2.0), Qwen2.5 (Apache 2.0 for most sizes) and Phi-3 (MIT). Each model's license must be checked before use | MIT (runtimes) / model-specific |
| Evaluation metrics | Evaluation | Custom retention metrics (entity, decision, constraint, state, open-issue) using spaCy and embedding matching; `rouge-score` and `bert-score` as supplementary reference metrics | Apache 2.0 / MIT |
| Statistics and plots | Evaluation | SciPy, matplotlib (and optionally seaborn) | BSD |
| Testing | All | pytest | MIT |
| User interface | UI | Streamlit | Apache 2.0 |
| Version control / environment | All | Git, `venv` / pip (or conda) | GPL-2.0 / PSF |

### Notes on the Stack

- **Local-first:** embeddings, baselines and continuation tests are intended to run locally, so results are reproducible without paid services or API keys.
- **Explainability over black boxes:** where a rule-based or feature-based option exists (extraction, scoring, redundancy), it is preferred as the primary method, with small open LLMs as an optional aid that must be evaluated rather than assumed to help.
- **Hardware awareness:** if local hardware cannot run a 7B-class model, smaller open models can be substituted. The substitution must be recorded, since it affects baseline and continuation results.
- **Licenses:** the license column is indicative only. Licenses must be verified when a tool or model is actually adopted, particularly for model weights, which often carry their own terms.

Final choices and versions are documented in `progress.md` for each implemented stage.

## 11. Project Scope

**In scope**

- Text-based AI conversations (user/assistant turns)
- Structured, token-budgeted context packs
- Comparison against summarization and extractive baselines
- Measurable evaluation, including a downstream continuation test
- A simple Streamlit interface for demonstration

**Out of scope (unless explicitly added later)**

- Being a general chatbot or general-purpose summarizer
- Multimodal conversations (images, audio, files)
- Model training or fine-tuning as a primary contribution
- Production deployment, authentication or multi-user features

## 12. Known Limitations

- Importance of information is partly task-dependent and subjective; scoring is heuristic-based and imperfect.
- Automatic extraction of decisions, constraints and open issues from free-form dialogue is error-prone.
- Compression under a fixed budget is lossy by nature; some information will always be dropped.
- Evaluation depends on reference annotations and on the LLM used for continuation tests, which may limit generalization.
- Results will depend on the conversations used for evaluation; conclusions should not be over-generalized.