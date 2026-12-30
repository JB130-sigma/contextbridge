import base64
from dataclasses import asdict
import io
from pathlib import Path
import time
from typing import Any, Dict, List, Optional
import zipfile
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from contextbridge.evaluator import ReferenceItem, get_sample_evaluation_dataset
from contextbridge.handoff import HandoffResult, MODEL_DISPLAY_LABELS, build_handoff_prompt
from contextbridge.parser import Turn, parse_json, parse_transcript
from contextbridge.pipeline import run_pipeline

app = FastAPI(title="ContextBridge API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class CompressRequest(BaseModel):
    transcript: Optional[str] = None
    turns: Optional[List[Dict[str, Any]]] = None
    budget: int = 500
    references: Optional[List[Dict[str, Any]]] = None
    target_model: Optional[str] = "claude"
    recent_turns: int = 2


class HandoffRequest(BaseModel):
    transcript: Optional[str] = None
    turns: Optional[List[Dict[str, Any]]] = None
    budget: int = 1500
    target_model: str = "claude"
    recent_turns: int = 2


@app.get("/api/health")
def health():
    return {"status": "ok", "version": "1.0.0"}


@app.get("/api/portfolio/summary")
def portfolio_summary():
    """Return high-level live architecture and capability metrics for portfolio display."""
    from contextbridge.samples import ALL_SAMPLES

    domains = sorted({s.domain for s in ALL_SAMPLES})
    return {
        "name": "ContextBridge",
        "version": "1.0.0",
        "tagline": "Task-Preserving Context Compression for LLM Handoffs",
        "stats": {
            "sample_projects": len(ALL_SAMPLES),
            "domains": domains,
            "fact_categories": 8,
            "privacy_categories": 8,
            "extraction_types": 14,
            "handoff_sections": 8,
            "api_endpoints": 13,
        },
        "models": [
            {"id": key, "label": label}
            for key, label in MODEL_DISPLAY_LABELS.items()
        ],
        "guarantees": [
            "Zero-hallucination verbatim extraction",
            "Non-droppable technical anchor protocol",
            "Offline-first FastEmbed fidelity scoring",
            "No Node.js build step required",
        ],
    }


@app.get("/api/sample")
def get_sample():
    """Retrieve sample benchmark dataset with pre-annotated critical references."""
    dataset = get_sample_evaluation_dataset()
    transcript = "\n\n".join(f"{t.role.capitalize()}: {t.text}" for t in dataset.turns)
    refs = [
        {"category": r.category, "text": r.text, "keywords": r.keywords}
        for r in dataset.references
    ]
    return {
        "dataset_id": dataset.dataset_id,
        "transcript": transcript,
        "references": refs,
        "turns": [{"index": t.index, "role": t.role, "text": t.text} for t in dataset.turns],
    }


@app.post("/api/compress")
def compress_conversation(req: CompressRequest):
    """Run ContextBridge pipeline and comparison baselines."""
    turns: List[Turn] = []
    if req.turns:
        turns = parse_json(req.turns)
    elif req.transcript:
        turns = parse_transcript(req.transcript)
    else:
        raise HTTPException(status_code=400, detail="Either 'transcript' or 'turns' must be provided.")

    if not turns:
        raise HTTPException(status_code=400, detail="No conversation turns could be parsed.")

    ref_objects: List[ReferenceItem] = []
    if req.references:
        for r in req.references:
            ref_objects.append(
                ReferenceItem(
                    category=r.get("category", "entity"),
                    text=r.get("text", ""),
                    keywords=r.get("keywords", []),
                )
            )

    t0 = time.perf_counter()
    result = run_pipeline(turns=turns, budget=req.budget, references=ref_objects)

    # Attach structured handoff prompt and target window metrics (reusing pipeline_result)
    try:
        target_model = req.target_model or "claude"
        handoff_data = build_handoff_prompt(
            turns=turns,
            budget=req.budget,
            target_model=target_model,
            recent_turns_count=req.recent_turns,
            pipeline_result=result,
        )
        result["handoff"] = asdict(handoff_data)

        # Run fidelity check comparing handoff against source turns
        from contextbridge.fidelity import check_fidelity
        fid_report = check_fidelity(source=turns, handoff_markdown=handoff_data.markdown)
        result["fidelity"] = fid_report.to_dict()
    except Exception as exc:
        result["handoff_error"] = str(exc)

    result.setdefault("metadata", {})["processing_time_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return result


class FidelityRequest(BaseModel):
    transcript: str
    handoff_markdown: str


@app.post("/api/fidelity")
def run_fidelity_check(req: FidelityRequest):
    """Run fidelity verification and semantic similarity check."""
    from contextbridge.fidelity import check_fidelity

    if not req.transcript:
        raise HTTPException(status_code=400, detail="Source transcript must be provided.")
    report = check_fidelity(source=req.transcript, handoff_markdown=req.handoff_markdown)
    return report.to_dict()


@app.post("/api/handoff")
def create_handoff(req: HandoffRequest):
    """Build a structured, hallucination-safe handoff prompt for LLM B."""
    turns: List[Turn] = []
    if req.turns:
        turns = parse_json(req.turns)
    elif req.transcript:
        turns = parse_transcript(req.transcript)
    else:
        raise HTTPException(status_code=400, detail="Either 'transcript' or 'turns' must be provided.")

    if not turns:
        raise HTTPException(status_code=400, detail="No conversation turns could be parsed.")

    res = build_handoff_prompt(
        turns=turns,
        budget=req.budget,
        target_model=req.target_model,
        recent_turns_count=req.recent_turns,
    )
    return asdict(res)


class LoopRequest(BaseModel):
    task_prompt: str
    max_iterations: int = 5
    strictness: str = "balanced"  # strict | balanced | permissive
    style: str = "detailed"        # concise | detailed


@app.post("/api/loop")
def create_looping_prompt(req: LoopRequest):
    """Convert an arbitrary task prompt into an autonomous self-iterating loop prompt."""
    from contextbridge.looper import LoopConfig, convert_to_looping_prompt

    if not req.task_prompt.strip():
        raise HTTPException(status_code=400, detail="Task prompt must not be empty.")

    cfg = LoopConfig(
        max_iterations=req.max_iterations,
        strictness=req.strictness,
        style=req.style,
    )
    res = convert_to_looping_prompt(req.task_prompt, config=cfg)
    return res.to_dict()


class DocRequest(BaseModel):
    source_text: str
    handoff_markdown: Optional[str] = None
    project_name: str = "Project"
    include_tasks: bool = False
    include_decisions: bool = False


class ProgressMergeRequest(BaseModel):
    existing_progress_md: str
    new_chat_text: str


class ZipDocsRequest(BaseModel):
    files: Dict[str, str]
    project_name: str = "project"


@app.post("/api/docs/zip")
def zip_custom_docs(req: ZipDocsRequest):
    """Package user-edited documentation files into a fresh base64-encoded ZIP archive."""
    if not req.files:
        raise HTTPException(status_code=400, detail="files mapping must not be empty.")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for filename, content in req.files.items():
            # Strip directory traversal components for safety
            safe_name = Path(filename).name
            if safe_name:
                zf.writestr(safe_name, content or "")

    return {
        "zip_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
        "filename": f"{(req.project_name or 'project').strip().replace(' ', '-')}-docs.zip",
        "file_count": len(req.files),
    }


@app.post("/api/docs")
def generate_documentation(req: DocRequest):
    """Generate project documentation (README, Architecture, Workflow, Agent_rules, progress.md)."""
    from contextbridge.docgen import generate_docs

    if not req.source_text.strip():
        raise HTTPException(status_code=400, detail="source_text must not be empty.")

    result = generate_docs(
        source_text=req.source_text,
        handoff_markdown=req.handoff_markdown,
        include_tasks=req.include_tasks,
        include_decisions=req.include_decisions,
        project_name=req.project_name,
    )
    return {
        "docs": result.to_dict(),
        "zip_b64": result.to_zip_b64(),
    }


@app.post("/api/docs/merge-progress")
def merge_progress_md(req: ProgressMergeRequest):
    """Merge new chat content into an existing progress.md without duplicates."""
    from contextbridge.docgen import merge_progress

    if not req.new_chat_text.strip():
        raise HTTPException(status_code=400, detail="new_chat_text must not be empty.")

    updated = merge_progress(req.existing_progress_md, req.new_chat_text)
    return {"progress_md": updated}


class PrivacyRequest(BaseModel):
    text: str
    redact: bool = False   # if True, return redacted_text; else just warn


@app.post("/api/privacy")
def run_privacy_scan(req: PrivacyRequest):
    """Scan text for sensitive data (API keys, emails, phones, JWTs, etc.)."""
    from contextbridge.privacy import scan_for_sensitive_data

    if not req.text.strip():
        raise HTTPException(status_code=400, detail="text must not be empty.")

    report = scan_for_sensitive_data(req.text)
    result = report.to_dict()
    if not req.redact:
        # Do not expose redacted text when caller only wants warnings
        result.pop("redacted_text", None)
    return result


@app.get("/api/samples")
def list_sample_chats():
    """List available benchmark sample chats (metadata only)."""
    from contextbridge.samples import list_samples
    return {"samples": list_samples()}


@app.get("/api/samples/{sample_id}")
def get_sample_chat(sample_id: str):
    """Retrieve a specific sample chat by ID, including the full transcript."""
    from contextbridge.samples import get_sample, SAMPLE_MAP

    if sample_id not in SAMPLE_MAP:
        raise HTTPException(status_code=404, detail=f"Sample '{sample_id}' not found.")

    s = get_sample(sample_id)
    return {
        "id": s.id,
        "title": s.title or s.id.replace("_", " ").title(),
        "domain": s.domain,
        "description": s.description,
        "tags": s.tags,
        "transcript": s.transcript,
        "expected_key_facts": s.expected_key_facts,
        "expected_goals": s.expected_goals,
    }


# Mount static directory for built React frontend if directory exists
static_dir = Path(__file__).parent / "static"
if static_dir.exists():
    app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")
