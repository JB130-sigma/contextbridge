"""Key Facts Extraction module for ContextBridge.

Extracts immutable, high-precision technical facts (file paths, URLs, CLI commands,
semantic versions, ports/numbers, code identifiers, and environment variables).
Every key fact is guaranteed to be an exact verbatim substring of the source text
and is anchored as non-droppable during budget-constrained context handoff.
"""

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional, Set, Union
from contextbridge.parser import Turn


@dataclass
class KeyFact:
    """A verbatim technical fact extracted from source text."""

    text: str
    fact_type: str  # "path", "url", "command", "version", "number", "identifier"
    source_turn_index: int
    context: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


# Regex patterns for high-precision technical entity extraction
URL_PATTERN = re.compile(r"https?://[^\s<>\"'`]+|(?<!\w)/api/[a-zA-Z0-9_\-/]+")

# File and directory paths (Windows, Unix, relative, package files, extensions)
PATH_PATTERN = re.compile(
    r"(?:[a-zA-Z]:[\\/][a-zA-Z0-9_.\-\\/]+|"  # Windows absolute path
    r"(?:/(?:[\w.\-]+/)+[\w.\-]+)|"             # Unix absolute path
    r"(?:(?:\.\.?[\\/])?(?:[\w.\-]+[\\/])+[\w.\-]+)|"  # Relative path with slash
    r"\b[\w\-]+\.(?:py|js|jsx|ts|tsx|json|yaml|yml|toml|md|html|css|sql|sh|onnx|txt)\b)"  # Named file with extension
)

# CLI commands and shell invocations
COMMAND_PATTERN = re.compile(
    r"(?:[`\$>]\s*|^[ \t]*)(?P<cmd>"
    r"python(?:\d(?:\.\d+)?)?\s+(?:-m\s+)?[\w.\-]+(?:[ \t]+[^\n`$;]+)*|"
    r"uvicorn\s+[\w.:\-]+(?:[ \t]+[^\n`$;]+)*|"
    r"pytest(?:\s+[^\n`$;]+)*|"
    r"npm\s+(?:run\s+[\w\-]+|install|test|build)(?:[ \t]+[^\n`$;]+)*|"
    r"pnpm\s+[\w\-]+(?:[ \t]+[^\n`$;]+)*|yarn\s+[\w\-]+(?:[ \t]+[^\n`$;]+)*|"
    r"git\s+(?:checkout|commit|push|pull|clone|merge|status|branch|add|diff)(?:\s+[^\n`$;]+)*|"
    r"docker(?:-compose|\s+compose)?\s+[\w\-]+(?:[ \t]+[^\n`$;]+)*|"
    r"pip\s+install(?:\s+[\w.\-=<>~]+)+"
    r")",
    re.MULTILINE,
)

# Semantic versions and package release constraints
VERSION_PATTERN = re.compile(
    r"\b(?:v\d+\.\d+(?:\.\d+)?(?:-[a-zA-Z0-9_.]+)?|"
    r"(?:Python|Node|React|FastAPI|PostgreSQL|MongoDB|pytest)\s+(?:v?[\d\.]+)|"
    r"[\w\-]+(?:==|>=|<=|~=)\d+[\w.\-]*|"
    r"@(?:latest|next|alpha|beta|\d+\.\d+\.\d+))\b",
    re.IGNORECASE,
)

# Technical numbers: ports, token quotas, memory limits, timeouts, percentages
NUMBER_PATTERN = re.compile(
    r"\b(?:"
    r"port\s+\d{2,5}|"
    r"\d+\s*(?:tokens?|token budget)|"
    r"\d+\s*(?:ms|sec|seconds?|min|minutes?)|"
    r"\d+\s*(?:MB|GB|KB|TB)|"
    r"\d+(?:\.\d+)?%\s*(?:retention|compression|downtime|accuracy|schema)?"
    r")\b",
    re.IGNORECASE,
)

# Code identifiers: SCREAMING_SNAKE env vars, CamelCase classes, backticked symbols
IDENTIFIER_PATTERN = re.compile(
    r"(?:`([a-zA-Z0-9_.\-]+)`|\b([A-Z][A-Z0-9_]{2,})\b|\b([A-Z][a-zA-Z0-9]{2,}(?:Handler|Service|Controller|Config|Model|Embedder|Parser|Agent|Result|Processor|Filler|Bridge|Auth))\b)"
)

# Known engineering tools, frameworks, databases, and AI libraries in prose
TECH_TOOL_PATTERN = re.compile(
    r"\b(?:"
    r"FastAPI|PostgreSQL|MongoDB|Redis|Alembic|Docker|PyYAML|Pydantic|SQLAlchemy|"
    r"PyTorch|TensorFlow|HuggingFace|fastembed|spaCy|NLTK|Scikit-learn|NumPy|Pandas|"
    r"Matplotlib|Streamlit|Uvicorn|Gunicorn|Celery|Kafka|RabbitMQ|Elasticsearch|"
    r"SQLite|MySQL|LangGraph|CrewAI|Vite|Tailwind|Ollama|OpenRouter|Gemini|Babel|"
    r"React|Vue|Angular|Next\.js|Node\.js|Express|Flask|Django"
    r")\b",
    re.IGNORECASE,
)

# Explicit technical and project declarations in text (e.g. Project: ..., Database: ...)
DECLARATION_PATTERN = re.compile(
    r"\b(?:Project|System|Platform|Service|Entity|Model|Database|Tool)\s*[:\-]\s*([A-Za-z0-9_\-\.\s&]{2,40}?)(?=[,\.\n;]|$)",
    re.IGNORECASE,
)


def verify_fact_verbatim(fact_text: str, source_text: str) -> bool:
    """Verify that a candidate fact exists verbatim in the source text."""
    if not fact_text or not source_text:
        return False
    return fact_text in source_text


def extract_key_facts_from_text(text: str, turn_index: int = 0) -> List[KeyFact]:
    """Extract technical key facts from a text string with verbatim guarantee."""
    facts: List[KeyFact] = []
    seen: Set[str] = set()

    def add_fact(raw: str, ftype: str):
        clean = raw.strip(" \t\n`'\",;()")
        if clean and clean not in seen and len(clean) >= 2:
            # Strictly verify verbatim presence in the source text
            if verify_fact_verbatim(clean, text):
                seen.add(clean)
                facts.append(
                    KeyFact(
                        text=clean,
                        fact_type=ftype,
                        source_turn_index=turn_index,
                        context=text[:120],
                    )
                )

    # 1. URLs
    for m in URL_PATTERN.finditer(text):
        add_fact(m.group(0), "url")

    # 2. Paths
    for m in PATH_PATTERN.finditer(text):
        add_fact(m.group(0), "path")

    # 3. CLI Commands
    for m in COMMAND_PATTERN.finditer(text):
        cmd = m.group("cmd") if "cmd" in m.groupdict() and m.group("cmd") else m.group(0)
        add_fact(cmd, "command")

    # 4. Semantic Versions
    for m in VERSION_PATTERN.finditer(text):
        add_fact(m.group(0), "version")

    # 5. Technical Numbers & Ports
    for m in NUMBER_PATTERN.finditer(text):
        add_fact(m.group(0), "number")

    # 6. Explicit Project, Entity & Service Declarations (higher specificity)
    for m in DECLARATION_PATTERN.finditer(text):
        raw_decl = m.group(1).strip()
        if raw_decl and len(raw_decl) >= 3:
            add_fact(raw_decl, "project")

    # 7. Known Tech Tools, Libraries, Frameworks (higher specificity than generic identifiers)
    for m in TECH_TOOL_PATTERN.finditer(text):
        add_fact(m.group(0), "tool")

    # 8. Identifiers and Code Symbols
    for m in IDENTIFIER_PATTERN.finditer(text):
        raw = m.group(1) or m.group(2) or m.group(3)
        if raw and not raw.lower() in {"user", "assistant", "system", "true", "false", "none"}:
            add_fact(raw, "identifier")

    return facts


def extract_key_facts(turns: Union[List[Turn], str]) -> List[KeyFact]:
    """Extract and deduplicate key facts across conversation turns or plain text."""
    if isinstance(turns, str):
        from contextbridge.parser import parse_transcript
        turn_objects = parse_transcript(turns)
    else:
        turn_objects = turns

    all_facts: List[KeyFact] = []
    seen_texts: Set[str] = set()

    for turn in turn_objects:
        turn_facts = extract_key_facts_from_text(turn.text, turn_index=turn.index)
        for f in turn_facts:
            # Case-normalized deduplication while keeping original casing in fact.text
            norm_key = (f.fact_type, f.text.lower())
            if norm_key not in seen_texts:
                seen_texts.add(norm_key)
                all_facts.append(f)

    return all_facts
