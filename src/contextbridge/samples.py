"""Sample Chats module for ContextBridge (M6).

Provides 5 realistic multi-turn chat transcripts across different domains:
  1. coding      — FastAPI auth refactor with JWT
  2. writing     — Blog post drafting with style constraints
  3. data_analysis — Pandas/SQL query optimization
  4. planning    — Product launch roadmap
  5. messy       — Mixed noisy input with UI artefacts, timestamps, and speaker aliases

Each sample is a SampleChat with:
  - id, domain, description
  - transcript (raw text, ready for parse_transcript())
  - expected_key_facts (verbatim strings that MUST survive handoff)
  - expected_goals (text fragments that should appear in extracted goals)

These are used by the Evaluation tab's extended metrics benchmark.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class SampleChat:
    """A single benchmark chat scenario."""

    id: str
    domain: str
    description: str
    transcript: str
    expected_key_facts: List[str] = field(default_factory=list)   # verbatim strings
    expected_goals: List[str] = field(default_factory=list)        # substring fragments
    title: str = ""
    tags: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Sample 1 — Coding: JWT Auth Refactor
# ---------------------------------------------------------------------------

SAMPLE_CODING = SampleChat(
    id="coding_jwt_refactor",
    domain="coding",
    description="FastAPI auth refactor from session cookies to JWT + refresh tokens",
    transcript="""User: Goal: refactor the UserAuth service to support JWT tokens with a refresh mechanism.
Assistant: Understood. Decision: we will use python-jose==3.3.0 for JWT signing and PyJWT is ruled out due to CVE-2022-29217.
User: Constraint: zero downtime — the old cookie-based sessions must keep working during the migration via a dual-auth middleware.
Assistant: Status: completed the JWT issuance endpoint at /api/auth/token. In progress: building the /api/auth/refresh endpoint.
User: Entity: auth_service.py. The signing secret is stored in SECRET_KEY env variable. Next step: write pytest tests covering token expiry and refresh rotation.
Assistant: I will write tests in tests/test_auth.py. The token expiry is 15 minutes for access tokens and 7 days for refresh tokens.
User: Decision: refresh tokens will be stored in Redis, key prefix auth:refresh:<user_id>.
Assistant: Completed: /api/auth/refresh endpoint is live. Issue: Redis connection times out under load — needs connection pooling.
User: Next step: add aioredis connection pool with max_connections=50. Blocker: staging Redis instance is unreachable until DevOps rotates credentials.""",
    expected_key_facts=[
        "python-jose==3.3.0",
        "/api/auth/token",
        "/api/auth/refresh",
        "auth_service.py",
        "tests/test_auth.py",
        "SECRET_KEY",
        "auth:refresh:<user_id>",
        "max_connections=50",
    ],
    expected_goals=[
        "JWT tokens",
        "refresh",
    ],
)


# ---------------------------------------------------------------------------
# Sample 2 — Writing: Blog Post Draft
# ---------------------------------------------------------------------------

SAMPLE_WRITING = SampleChat(
    id="writing_blog_post",
    domain="writing",
    description="Collaborative blog post drafting with SEO and tone constraints",
    transcript="""You said: Goal: write a 1500-word blog post titled "10 Mistakes Every Junior Developer Makes" for the DevCircle publication.
ChatGPT said: Decision: tone will be empathetic and practical, not condescending. We will use second-person ("you") throughout.
You said: Constraint: no jargon without explanation. Target audience: developers with 0-2 years experience. SEO keyword: "junior developer mistakes".
ChatGPT said: Status: completed introduction and mistakes 1-4. In progress: mistakes 5-7 on debugging practices.
You said: Next step: add a concrete code example for mistake #3 (ignoring error return values). Entity: code_snippet_3.py.
ChatGPT said: Done: mistakes 1-7 complete. Decision: add a "Quick Fix" summary box after each mistake section for scannability.
You said: Constraint: each mistake section must be under 200 words. The post must be ready for editorial review by 2024-03-15.
ChatGPT said: Completed draft through mistake #10. Open task: proofread for passive voice and add internal links to DevCircle style guide.""",
    expected_key_facts=[
        "1500-word",
        "DevCircle",
        "junior developer mistakes",
        "code_snippet_3.py",
        "200 words",
        "2024-03-15",
    ],
    expected_goals=[
        "blog post",
        "junior developer",
    ],
)


# ---------------------------------------------------------------------------
# Sample 3 — Data Analysis: Query Optimisation
# ---------------------------------------------------------------------------

SAMPLE_DATA_ANALYSIS = SampleChat(
    id="data_analysis_query_opt",
    domain="data_analysis",
    description="Pandas + PostgreSQL query optimisation for a slow reporting pipeline",
    transcript="""Human: Goal: speed up the nightly reporting pipeline — currently takes 47 minutes, target is under 5 minutes.
AI: Decision: profile with cProfile first before any code changes. The pipeline entry point is etl_pipeline.py.
Human: Constraint: we cannot change the PostgreSQL schema — operations team owns it. Python version is 3.11.
AI: Status: profiling complete. Bottleneck is the pandas merge on orders_df and customers_df — O(n²) join on non-indexed column customer_id.
Human: Next step: add a database-side index CREATE INDEX idx_orders_customer ON orders (customer_id); and switch to SQL join instead of pandas merge.
AI: Decision: replace the in-memory merge with a single SQL query using JOIN. The query will be encapsulated in queries/reports.sql.
Human: Status: index added. Runtime dropped from 47 minutes to 12 minutes. Still above target.
AI: In progress: vectorising the pandas apply() calls in transform_pipeline.py using numpy operations.
Human: Completed: vectorisation reduced transform step from 8 minutes to 40 seconds. Total pipeline now at 4 minutes 12 seconds. Goal achieved.
AI: Open task: schedule the optimised pipeline as a cron job at 02:00 UTC using APScheduler. Entity: scheduler_config.yaml.""",
    expected_key_facts=[
        "47 minutes",
        "etl_pipeline.py",
        "customer_id",
        "CREATE INDEX idx_orders_customer ON orders (customer_id)",
        "queries/reports.sql",
        "transform_pipeline.py",
        "4 minutes 12 seconds",
        "02:00 UTC",
        "scheduler_config.yaml",
    ],
    expected_goals=[
        "reporting pipeline",
        "5 minutes",
    ],
)


# ---------------------------------------------------------------------------
# Sample 4 — Planning: Product Launch Roadmap
# ---------------------------------------------------------------------------

SAMPLE_PLANNING = SampleChat(
    id="planning_product_launch",
    domain="planning",
    description="SaaS product launch planning with milestones and dependencies",
    transcript="""User: Goal: plan the v1.0 launch of DataLens, a SaaS analytics dashboard, targeting Q2 2024.
Assistant: Decision: launch in three phases — Alpha (internal), Beta (invite-only), GA (public).
User: Constraint: the beta must launch before 2024-04-01 to meet investor commitments. Budget: $50,000 for marketing.
Assistant: Status: Alpha complete — 12 internal testers onboarded. In progress: Beta onboarding flow.
User: Decision: Beta will be capped at 200 users. Invite codes will be distributed via the waitlist at datalens.io/waitlist.
Assistant: Completed: Beta invite system live. Open task: set up Stripe billing for the GA launch — plan tiers are Starter $29/mo and Pro $99/mo.
User: Next step: finalise the privacy policy with legal team. Blocker: legal review takes 3 weeks — must start by 2024-03-10.
Assistant: Entity: launch_checklist.md. Decision: set GA launch date as 2024-05-15. The Kubernetes cluster will auto-scale to 500 concurrent users.
User: Constraint: GDPR compliance required for EU users — data residency in Frankfurt region (eu-central-1).""",
    expected_key_facts=[
        "Q2 2024",
        "2024-04-01",
        "$50,000",
        "200 users",
        "datalens.io/waitlist",
        "$29/mo",
        "$99/mo",
        "2024-03-10",
        "launch_checklist.md",
        "2024-05-15",
        "eu-central-1",
    ],
    expected_goals=[
        "DataLens",
        "v1.0 launch",
    ],
)


# ---------------------------------------------------------------------------
# Sample 5 — Messy: Noisy input with UI artefacts
# ---------------------------------------------------------------------------

SAMPLE_MESSY = SampleChat(
    id="messy_noisy_chat",
    domain="messy",
    description="Noisy chat with copy-paste UI artefacts, timestamps, duplicate lines, and mixed speaker labels",
    transcript="""Tuesday, March 12
You said:
Goal: migrate InventoryService from REST to gRPC. Target latency: under 10ms p99.

ChatGPT said:
Copy
Regenerate
Understood. Decision: use grpcio==1.62.0 and protobuf==4.25.3.

You said:
Constraint: backward compatibility — existing REST clients must keep working via a grpc-gateway proxy.

Model: GPT-4o
Copy

ChatGPT said:
Thought for 5 seconds
Status: completed proto definition in inventory.proto. Endpoint: grpc://inventory-service:50051.

You said:
Next step: write the server stub in server.py and integration test in tests/test_grpc.py.

Copy

ChatGPT said:
Thought for 12 seconds
In progress: server stub at 60% complete.

You said:
Decision: use buf.build/lint for proto linting in CI. Entity: .github/workflows/ci.yml.

ChatGPT said:
Completed: server stub done. Blocker: grpc-gateway config is missing TLS certificate — need cert.pem from DevOps.

You said:
Regenerate
Next step: request cert.pem from DevOps, then configure TLS in gateway_config.yaml.

Tuesday, March 12""",
    expected_key_facts=[
        "10ms p99",
        "grpcio==1.62.0",
        "protobuf==4.25.3",
        "inventory.proto",
        "grpc://inventory-service:50051",
        "server.py",
        "tests/test_grpc.py",
        ".github/workflows/ci.yml",
        "cert.pem",
        "gateway_config.yaml",
    ],
    expected_goals=[
        "gRPC",
        "InventoryService",
    ],
)


# ---------------------------------------------------------------------------
# Sample 6 — Full-Stack AI: Production RAG Assistant (with Code Revision Dedup)
# ---------------------------------------------------------------------------

SAMPLE_FULLSTACK_RAG = SampleChat(
    id="fullstack_rag_assistant",
    domain="ai_engineering",
    title="Production RAG Assistant",
    description="Long-form FastAPI + pgvector + FastEmbed RAG build with 2 revisions of rag_service.py for code artifact deduplication",
    tags=["FastAPI", "pgvector", "SSE", "Code Dedup"],
    transcript="""User: Goal: build a production RAG document assistant called DocPulse that lets engineering teams upload PDFs, chunk them intelligently, store embeddings in PostgreSQL with pgvector, and stream grounded answers with inline citations over Server-Sent Events (SSE).
Assistant: That sounds like a solid architecture! I will help you design and implement DocPulse step by step. First, let's clarify the tech stack and constraints before writing any code.
User: Decision: use FastAPI for the backend API, FastEmbed with bge-small-en-v1.5 for offline embeddings, and PostgreSQL with pgvector extension on port 5432 for vector similarity search.
Assistant: Great choice — running FastEmbed locally avoids per-token embedding costs and keeps internal engineering docs private. Decision: use HNSW indexing (m=16, ef_construction=64) in pgvector so cosine similarity queries stay under 35ms p95 at 100k chunks.
User: Constraint: zero external LLM calls allowed during document ingestion or indexing. Maximum upload size is 25 MB per PDF, and chunk size must be 512 tokens with 64-token overlap.
Assistant: Understood. Let's draft the initial retrieval helper in rag_service.py:
```python
# rag_service.py
def search_chunks(query: str, top_k: int = 5):
    # v1: naive flat scan without metadata filtering
    return db.execute("SELECT content FROM doc_chunks LIMIT %s", (top_k,))
```
User: Good start, but we need proper cosine distance ordering, workspace tenant isolation via workspace_id, and minimum similarity threshold 0.62 so the model stops citing irrelevant chunks.
Assistant: Also, I realized we should track which document page each citation comes from. Status: completed PDF ingestion endpoint at /api/documents/upload and Alembic migration in migrations/001_init_pgvector.py.
User: Wait, let's also add an API key warning note — one developer accidentally pasted a staging key sk-notreal1234567890abcdefghijklmnopqr earlier, so remind the team to keep secrets in .env only.
Assistant: Good catch! I will document that in docs/security.md and never hardcode credentials. Here is the revised rag_service.py with tenant isolation, HNSW cosine search, and similarity filtering:
```python
# rag_service.py
def search_chunks(query_vec: list[float], workspace_id: str, top_k: int = 6, min_score: float = 0.62):
    # v2: tenant-scoped HNSW cosine similarity with citation metadata
    sql = '''
        SELECT id, doc_name, page_num, content, 1 - (embedding <=> %s::vector) AS score
        FROM doc_chunks
        WHERE workspace_id = %s
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    '''
    rows = db.execute(sql, (query_vec, workspace_id, query_vec, top_k)).fetchall()
    return [r for r in rows if r.score >= min_score]
```
User: That looks much cleaner. Status: completed SSE streaming endpoint at /api/chat/stream. In progress: wiring inline citation badges [1], [2] in the frontend React panel.
Assistant: Note on evaluation: we tested on 40 internal runbook PDFs and hit 91.5% citation precision with 28ms median retrieval latency. Let's keep monitoring cache hit rate in Redis.
User: Blocker: large scanned PDFs fail text extraction because pypdf returns empty strings. Next step: add OCR fallback using rapidocr-onnxruntime inside ingestion/ocr_fallback.py and write regression tests in tests/test_rag_pipeline.py.
Assistant: Sounds good. After OCR fallback is merged, we should run `python -m pytest tests/test_rag_pipeline.py` and verify Docker Compose startup with `docker compose up --build`.
User: Constraint: every streamed answer must include source filenames and page numbers verbatim, or explicitly reply "not in uploaded docs" when similarity is below 0.62.""",
    expected_key_facts=[
        "FastAPI",
        "PostgreSQL",
        "pgvector",
        "port 5432",
        "25 MB",
        "512 tokens",
        "rag_service.py",
        "/api/documents/upload",
        "migrations/001_init_pgvector.py",
        "/api/chat/stream",
        "ingestion/ocr_fallback.py",
        "tests/test_rag_pipeline.py",
    ],
    expected_goals=[
        "RAG document assistant",
        "DocPulse",
    ],
)


# ---------------------------------------------------------------------------
# Sample 7 — MLOps: Real-Time Fraud Detection Pipeline
# ---------------------------------------------------------------------------

SAMPLE_MLOPS_FRAUD = SampleChat(
    id="mlops_fraud_pipeline",
    domain="mlops",
    title="Real-Time Fraud Detection",
    description="Streaming Kafka + Feast + XGBoost fraud scoring pipeline with drift monitoring and SLA constraints",
    tags=["Kafka", "XGBoost", "MLOps", "Prometheus"],
    transcript="""User: Goal: deploy a real-time card fraud scoring pipeline called SentinelML that scores every payment event in under 45ms p99 while maintaining recall above 94% on high-value disputes.
Assistant: Let's break this down into ingestion, feature store, model serving, and monitoring. What is your current streaming and training setup?
User: Decision: consume payment transactions from Kafka topic payments.raw.v2, enrich them via Feast online feature store backed by Redis Cluster, and score using XGBoost served via FastAPI.
Assistant: Makes sense! Separating online features in Redis from offline Parquet snapshots in S3 prevents training-serving skew. Remember to log feature timestamps so point-in-time joins stay leak-free.
User: Constraint: false positive rate must stay below 1.2% so legitimate customers are not blocked at checkout. Regulatory requirement: retain model input hashes and decision scores for 7 years in cold storage.
Assistant: Understood. Let's make sure the feature pipeline is deterministic. Status: completed Kafka consumer in services/kafka_consumer.py and Feast entity definition in feature_repo/card_features.py.
User: We saw a spike in scoring latency yesterday during peak traffic — p99 jumped from 31ms to 118ms! Any idea what caused it?
Assistant: Most likely Redis connection exhaustion or synchronous logging inside the request path. Let's profile `/api/v1/score` and move audit event publishing to an async background batcher.
User: Decision: switch audit logging from synchronous PostgreSQL inserts to buffered Kafka producer writes on topic fraud.decisions.audit. Also increased Redis pool max_connections to 120.
Assistant: Great mitigation! After applying that change, what did your load test show?
User: Status: load test at 3,200 req/sec brought p99 latency back down to 34ms. Model validation passed with 95.3% recall and 0.94% false positive rate on the March holdout set.
Assistant: Those numbers meet both SLA targets. Next, we should configure drift monitoring before turning on 100% production traffic.
User: Decision: run Evidently AI PSI drift checks hourly via Airflow DAG dags/fraud_drift_monitor.py and push metrics to Prometheus at http://prometheus.internal:9090/metrics.
Assistant: Blocker: shadow deployment alerted on missing merchant_category_code values for 4.8% of European card-not-present transactions.
User: Next step: add an explicit imputation fallback to "UNKNOWN_MCC" inside transformers/feature_clean.py and verify schema tests in tests/test_features.py before promoting SentinelML to 100% canary traffic.
Assistant: Also double-check the PagerDuty alert rule in monitoring/alerts.yaml so PSI above 0.25 pages the on-call ML engineer immediately.""",
    expected_key_facts=[
        "Kafka",
        "Redis",
        "FastAPI",
        "services/kafka_consumer.py",
        "feature_repo/card_features.py",
        "dags/fraud_drift_monitor.py",
        "http://prometheus.internal:9090/metrics",
        "transformers/feature_clean.py",
        "tests/test_features.py",
        "monitoring/alerts.yaml",
    ],
    expected_goals=[
        "fraud scoring pipeline",
        "SentinelML",
    ],
)


# ---------------------------------------------------------------------------
# Sample 8 — DevOps: Zero-Downtime Kubernetes EKS Migration
# ---------------------------------------------------------------------------

SAMPLE_DEVOPS_K8S = SampleChat(
    id="devops_k8s_migration",
    domain="devops",
    title="Kubernetes EKS Migration",
    description="Zero-downtime blue-green migration from EC2 Auto Scaling groups to EKS with Terraform, Helm, and rollback runbook",
    tags=["Kubernetes", "Terraform", "Helm", "Blue-Green"],
    transcript="""User: Goal: migrate the PayFlow checkout API from legacy EC2 Auto Scaling groups to Amazon EKS with zero downtime and full Terraform infrastructure-as-code reproducibility.
Assistant: Let's establish a safe blue-green cutover plan so we can shift traffic gradually and roll back in under 60 seconds if error rates spike.
User: Decision: use Terraform modules under infra/terraform/eks/ to provision the EKS control plane, managed node groups, and IAM IRSA roles. Use Helm chart charts/payflow-api/ for application deployments.
Assistant: Solid standard stack. For cost efficiency and resilience, consider splitting stateless API pods across three availability zones with topology spread constraints and PodDisruptionBudgets.
User: Constraint: checkout availability SLA is 99.99% during cutover. Monthly cloud spend cannot increase by more than 12% compared to the existing EC2 baseline.
Assistant: Got it. Let's configure Karpenter or HPA autoscaling so idle off-peak capacity scales down cleanly, while keeping a minimum of 4 warm replicas during business hours.
User: Status: completed Terraform state migration and staging EKS cluster provisioning. Staging API health check is green at https://staging-eks.payflow.internal/healthz.
Assistant: Good milestone. Before moving production traffic, let's verify observability, database connection pooling, and graceful shutdown hooks (`SIGTERM` handling with 30 seconds terminationGracePeriodSeconds).
User: Issue: during chaos testing on staging, killing a node caused brief 502 errors for 8 seconds because ALB target draining didn't wait for readiness probes to flip.
Assistant: Classic Kubernetes shutdown race! Add a `preStop` lifecycle hook sleeping 5 seconds before shutting down Uvicorn so the AWS Load Balancer Controller finishes deregistering the pod IP first.
User: Decision: added preStop sleep of 5 seconds and configured PgBouncer sidecar on port 6432 to keep PostgreSQL connection count under 200 across all autoscaled pods.
Assistant: Status: re-ran chaos test — zero 502 errors across 3 consecutive node terminations! Next, we need to finalize the weighted Route53 traffic shift plan: 10% -> 25% -> 50% -> 100%.
User: Blocker: security team requires Trivy container image scanning in .github/workflows/deploy.yml to block CRITICAL CVEs before production Helm upgrade is allowed.
User: Next step: wire Trivy scan step in .github/workflows/deploy.yml, run dry-run validation via `helm template payflow charts/payflow-api/`, and publish the rollback runbook in docs/rollback_runbook.md.
Assistant: Once Trivy passes and the runbook is reviewed by SRE, execute the 10% canary shift during the low-traffic Tuesday window at 03:00 UTC.""",
    expected_key_facts=[
        "Terraform",
        "infra/terraform/eks/",
        "charts/payflow-api/",
        "https://staging-eks.payflow.internal/healthz",
        "port 6432",
        "PostgreSQL",
        ".github/workflows/deploy.yml",
        "docs/rollback_runbook.md",
        "30 seconds",
        "5 seconds",
    ],
    expected_goals=[
        "PayFlow checkout API",
        "Amazon EKS",
    ],
)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

ALL_SAMPLES: List[SampleChat] = [
    SAMPLE_FULLSTACK_RAG,
    SAMPLE_MLOPS_FRAUD,
    SAMPLE_DEVOPS_K8S,
    SAMPLE_CODING,
    SAMPLE_WRITING,
    SAMPLE_DATA_ANALYSIS,
    SAMPLE_PLANNING,
    SAMPLE_MESSY,
]

SAMPLE_MAP = {s.id: s for s in ALL_SAMPLES}


def get_sample(sample_id: str) -> SampleChat:
    """Retrieve a sample chat by ID. Raises KeyError if not found."""
    return SAMPLE_MAP[sample_id]


def list_samples() -> List[dict]:
    """Return a list of sample metadata dicts (no transcript text)."""
    return [
        {
            "id": s.id,
            "title": s.title or s.id.replace("_", " ").title(),
            "domain": s.domain,
            "description": s.description,
            "tags": s.tags,
        }
        for s in ALL_SAMPLES
    ]
