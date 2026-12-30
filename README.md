# ContextBridge

**Task-Preserving Context Compression for LLM Handoffs**

ContextBridge converts any conversation, document, or project corpus into a compact, hallucination-safe handoff prompt so a secondary LLM can continue seamlessly where the first left off.

---

## Features

| Feature | Description |
|---------|-------------|
| **Handoff Prompt Builder** | 8-section structured handoff (GOAL · STATE · KEY FACTS · DECISIONS · TASKS · ARTIFACTS · RECENT CONTEXT · RULES) |
| **Chat Parser** | Auto-detects speakers (User/Human/You/ChatGPT/Claude/AI/Model). Falls back to paragraph splitting for plain text. Strips UI noise (Copy, Regenerate, timestamps, thinking accordions). |
| **Key Facts Extractor** | Verbatim extraction of URLs, paths, CLI commands, versions, ports/numbers, tech tools, identifiers. Never paraphrased; never dropped by the budget. |
| **Fidelity Check** | Sentence-level cosine similarity (FastEmbed), verbatim key-fact retention rate, coverage score, cost savings estimate. |
| **Looping Prompt Converter** | Converts any task prompt into a self-iterating autonomous loop (Plan → Execute → Verify → Log → Decide) with an editable success checklist. |
| **Docs Generator** | Generates README, Architecture, Workflow, Agent_rules, progress.md (+ optional Tasks.md / Decisions.md) offline. Inline edit, copy-per-file, **Download all as ZIP**. Progress merge without duplicates. |
| **Privacy Scanner** | Detects and optionally redacts API keys, JWTs, emails, phone numbers, SSNs, IP addresses, and password assignments. |
| **Sample Projects** | 8 built-in projects — 3 long-form engineering builds (**Production RAG Assistant**, **Real-Time Fraud Detection**, **Kubernetes EKS Migration**) plus 5 classic benchmark chats (coding, writing, data analysis, planning, messy). |
| **Baseline Comparison** | Extractive vs. LLM summarization vs. ContextBridge — side-by-side in the UI. |
| **Evaluation Metrics** | Compression ratio, key-fact verbatim recall (target 100%), semantic faithfulness (cosine similarity), coverage score, token stats, estimated cost saved. |

---

## Design Principles

1. **Anti-hallucination first** — only extract, score, and select from the input. Never invent.
2. **Explainable scoring** — every kept/dropped item has a score and reason.
3. **Offline-first, open-source only** — `fastembed` (BAAI/bge-small-en-v1.5), FastAPI, CDN React 18. No Node build step.
4. **No `[Turn X]` labels** — plain clean text output.
5. **Verbatim key facts are immune** — paths, commands, versions, URLs are never paraphrased or dropped by the token budget.

---

## Quick Start

$env:PYTHONPATH="src"; python -m uvicorn contextbridge.api:app --reload --host 127.0.0.1 --port 8000

### Prerequisites

- Python 3.10+
- `pip install -r requirements.txt` (or `pip install -e .`)

### Run the server

```powershell
cd "Context Bridge"
$env:PYTHONPATH = "src"
python -m uvicorn contextbridge.api:app --reload --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser.

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Server health check (`v1.0.0`) |
| `GET` | `/api/portfolio/summary` | Live project metadata, capabilities, and version-free model profiles |
| `GET` | `/api/sample` | Built-in benchmark dataset |
| `POST` | `/api/compress` | Full pipeline: parse → score → compress → handoff → fidelity (single-pass, returns `processing_time_ms`) |
| `POST` | `/api/handoff` | Build structured handoff prompt only |
| `POST` | `/api/fidelity` | Fidelity and semantic faithfulness check |
| `POST` | `/api/loop` | Convert task prompt to self-iterating loop |
| `POST` | `/api/docs` | Generate project documentation (ZIP included) |
| `POST` | `/api/docs/zip` | Re-package user-edited docs into a fresh ZIP archive |
| `POST` | `/api/docs/merge-progress` | Merge new chat updates into progress.md |
| `POST` | `/api/privacy` | Scan and optionally redact sensitive data |
| `GET` | `/api/samples` | List all 8 sample projects and benchmark chats |
| `GET` | `/api/samples/{id}` | Get a sample project by ID |

---

## Project Structure

```
src/contextbridge/
├── api.py            # FastAPI app — all endpoints
├── parser.py         # Turn dataclass, parse_transcript(), scrub_chat_noise()
├── preprocessor.py   # PreprocessedTurn, protected spans
├── embeddings.py     # FastEmbedder, cosine_similarity()
├── segmenter.py      # Topic segmentation
├── extractor.py      # 14 item types (goal, decision, constraint, fact, artifact…)
├── scorer.py         # Type priorities + scoring
├── redundancy.py     # Redundancy detection
├── compressor.py     # Token-budget compression
├── generator.py      # Context pack markdown generation
├── baselines.py      # Extractive + LLM summarization baselines
├── evaluator.py      # Evaluation metrics
├── pipeline.py       # run_pipeline() — full orchestration
├── facts.py          # Verbatim key facts extractor (8 categories)
├── handoff.py        # Structured handoff prompt builder
├── fidelity.py       # Semantic faithfulness checker
├── looper.py         # Looping prompt converter
├── docgen.py         # Docs generator + progress merge + ZIP
├── privacy.py        # Sensitive data detection and masking
├── samples.py        # 5 benchmark sample chats
└── static/
    └── index.html    # CDN React 18 + Babel standalone UI (no build step)
tests/
├── test_foundation.py
├── test_parser.py
├── test_preprocessor.py
├── test_embeddings.py
├── test_segmenter.py
├── test_extractor.py
├── test_scorer.py
├── test_redundancy.py
├── test_compressor.py
├── test_generator.py
├── test_baselines.py
├── test_evaluator.py
├── test_continuation.py
├── test_ui.py
├── test_integration.py
├── test_facts.py
├── test_handoff.py
├── test_fidelity.py
├── test_looper.py
├── test_docgen.py
├── test_privacy.py
└── test_samples.py
```

---

## Milestones

| Milestone | Status | Description |
|-----------|--------|-------------|
| M1 | ✅ Done | Chat parser + KEY FACTS extractor + new card types |
| M2 | ✅ Done | Handoff builder + budget rules + token stats |
| M3 | ✅ Done | Fidelity check + semantic faithfulness metrics |
| M4 | ✅ Done | Looping prompt converter tab |
| M5 | ✅ Done | Docs generator + ZIP + progress merge |
| M6 | ✅ Done | Privacy masking + sample chats + tests + README |

---

## Running Tests

```powershell
$env:PYTHONPATH = "src"
python -m pytest tests/ -v
```

All **105+ tests** should pass (90 from M1–M5 + 14 privacy + 11+ sample tests).

---

## Limitations

- **Credit card detection** is regex-only (no Luhn check) — may have false positives on long numbers.
- **Offline docs generation** quality depends on the extractor's ability to identify goals and decisions. Complex implicit structures benefit from running "Run & Compare" first to use the handoff's structured sections.
- **Token counting** uses a simple word-based heuristic (`len(text.split()) * 1.3`) rather than a tokenizer-specific count.
- **FastEmbed model** (`BAAI/bge-small-en-v1.5`) is downloaded on first run (~120 MB).

---

## License

MIT
