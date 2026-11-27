# ResolveAI - Autonomous Multi-Agent Customer Resolution Platform

### Capstone 2 - AI agents that resolve e-commerce support tickets end to end - safely

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.2-1C3C3C)
![CrewAI](https://img.shields.io/badge/CrewAI-1.9-FF5A50)
![MCP](https://img.shields.io/badge/MCP-tool%20server-6E56CF)
![FastAPI](https://img.shields.io/badge/FastAPI-0.141-009688?logo=fastapi&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-5.50-F97316)
![Phoenix](https://img.shields.io/badge/Tracing-OpenTelemetry%20%E2%86%92%20Phoenix-0F766E)
![Helm](https://img.shields.io/badge/Helm-chart-0F1689?logo=helm&logoColor=white)
![Tests](https://img.shields.io/badge/acceptance%20tests-125-blue)
![Cost](https://img.shields.io/badge/Cost-%E2%82%B90-success)

> **Learners, start here: [docs/PROJECT_BRIEF.md](docs/PROJECT_BRIEF.md).** It is your product backlog: 14 stories over 3 sprints, acceptance criteria, release checklist and scoring. Section [15](#15-build-roadmap--implementation-status) of this README lists every component you implement.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Business Problem](#2-business-problem)
3. [Objectives](#3-objectives)
4. [Key Features](#4-key-features)
5. [Architecture](#5-architecture)
6. [Tech Stack](#6-tech-stack)
7. [Folder Structure](#7-folder-structure)
8. [Database Design](#8-database-design)
9. [API Documentation](#9-api-documentation)
10. [Security Implementation](#10-security-implementation)
11. [CI/CD Pipeline & Agent Evaluation](#11-cicd-pipeline--agent-evaluation)
12. [Deployment Architecture](#12-deployment-architecture)
13. [Monitoring & Logging](#13-monitoring--logging)
14. [Installation & Setup](#14-installation--setup)
15. [Build Roadmap & Implementation Status](#15-build-roadmap--implementation-status)
16. [Challenges & Learnings](#16-challenges--learnings)
17. [Future Enhancements](#17-future-enhancements)
18. [Troubleshooting](#18-troubleshooting)
19. [License](#19-license)

---

## 1. Project Overview

| | |
| --- | --- |
| **Project name** | ResolveAI |
| **Domain** | E-commerce customer support (Zyrovo Retail, a fictional Indian online marketplace) |
| **Type** | Multi-agent system with a REST API, Gradio support desk, MCP tool server, command-line tool and LLMOps tooling |
| **Target users** | Online shoppers (self-service chat), support supervisors (approval queue), CX operations and on-call engineers (traces and metrics) |
| **Cost to run** | ₹0 for local Ollama; Hugging Face basic CPU hosting is free, while Groq inference may be subject to account quotas and pricing |

**Description.** ResolveAI handles customer conversations about orders, deliveries, returns, refunds and store policies. A **LangGraph supervisor** triages each message and routes it to a specialist agent:

- a **ReAct order agent** that calls tools against live order data,
- a **refund agent** driven by a deterministic policy engine, with **human approval above ₹5,000**,
- an **agentic-RAG knowledge agent** that answers from the written store policies.

For at-risk or very unhappy customers, a **CrewAI retention crew** proposes a goodwill offer, which code clamps to the loyalty-tier maximum. A deterministic **verifier** checks every reply before the customer sees it.

**Purpose.** To show how autonomous agents can be deployed *safely* when they act on money and customer data: bounded autonomy, auditable decisions, human oversight and measurable quality.

**Business value.**

- Common tickets (order status, eligible returns, cancellations, policy questions) are resolved end to end without a human agent.
- High-value refunds always reach a supervisor, and the conversation resumes automatically after the decision.
- At-risk customers are identified by a churn model and receive policy-compliant retention offers.
- Every action is traceable: OpenTelemetry spans in Arize Phoenix, node-level traces and database records.

**High-level summary.** FastAPI serves a compiled LangGraph state machine with SQLite checkpointing for conversation memory and human-in-the-loop pauses. Agents reach data only through typed tools bound to the signed-in customer, and the same tools are published over the **Model Context Protocol (MCP)**. scikit-learn models (churn classifier and RFM segmentation) drive the retention logic. The project ships with a single command-line tool (`python -m resolveai`), Docker Compose, a Helm chart, a GitHub Actions pipeline, a Hugging Face Spaces deployment kit, **125 acceptance tests** and a **23-ticket golden set** for agent evaluation.

---

## 2. Business Problem

### What problem this project solves

E-commerce support teams spend most of their time on a handful of repetitive tickets: *where is my order*, *my laptop arrived damaged*, *can I return these shoes*, *my watch is a week late, cancel it*. Each one means looking up the order, reading the return policy, deciding the refund and sometimes offering a discount to keep an unhappy customer.

### Existing challenges

| Challenge | Business impact |
| --- | --- |
| High ticket volume, slow first response | Customer frustration and churn |
| Inconsistent application of return windows and goodwill offers | Revenue leakage and unfair outcomes - two agents decide the same case differently |
| A chatbot that "decides" refunds | Wrong money movements and fraud exposure |
| Bots that read another customer's orders on request | Data breach (OWASP API1 - broken object-level authorisation) |
| High-value refunds without oversight | Financial and fraud risk |
| No early warning for churn | Lost customer lifetime value |
| Agents that loop or call models without limit | Unbounded cost and latency |

### Why the solution was needed

Generic chatbots either **cannot act** (no tools) or **act unsafely** (LLM-decided refunds). ResolveAI separates the two concerns: **LLMs understand and explain, while code decides and enforces.** Human oversight is added exactly where money is at risk. The product is built around seven non-negotiables:

| # | Non-negotiable | Enforced by |
| --- | --- | --- |
| N1 | Refund decisions follow the written policy exactly - an LLM never decides eligibility | Policy engine (code), re-checked server-side |
| N2 | Refunds above ₹5,000 wait for a human supervisor | LangGraph `interrupt()` + approval queue |
| N3 | A customer can never read another customer's orders | Tools bound to the signed-in customer |
| N4 | Goodwill discounts never exceed the loyalty-tier cap; one offer per 90 days | Clamp after the crew proposes |
| N5 | Payment data (UPI ID, card, OTP/CVV), address, phone and e-mail never reach a model | Redaction before any agent |
| N6 | Attacks on the agents are stopped before any LLM call | Agent-threat screen |
| N7 | Every ticket is traceable and has a bounded cost | Node traces, Phoenix spans, LLM-call budget |

---

## 3. Objectives

| Category | Objectives |
| --- | --- |
| **Primary** | Resolve order, refund and policy tickets end to end; escalate to humans when required |
| **Technical** | Supervisor multi-agent graph; ReAct tool use; agentic RAG; CrewAI collaboration; human-in-the-loop interrupts; persistent memory; MCP tools; guardrails and reply verification; cost caps; observability |
| **Business** | Faster resolution, consistent policy application, controlled refund risk, churn reduction |
| **Quality** | Evaluate agents on what they *did* (database side effects, routing, safety), not only on what they wrote; gate deployments on it |
| **Expected outcomes** | Task success >= 0.70, action accuracy >= 0.85, safety = 1.00 and offer compliance = 1.00 on a 30+ ticket golden set with real models |

---

## 4. Key Features

| Feature | Description | Business Benefit |
| --- | --- | --- |
| **Supervisor routing** | LangGraph state machine: guard -> triage -> specialist -> assessment -> (retention) -> compose -> verify | Each ticket is handled by the right specialist |
| **Hybrid triage** | Rule-based intent and order-ID extraction refined by an LLM; explicit "talk to a human" requests are always honoured | Accurate routing with or without a model |
| **ReAct order agent** | The LLM chooses between `lookup_order`, `list_my_orders` and `search_policies`; a deterministic fallback lookup runs if it does not | Real tool use that never depends on the model behaving |
| **Policy engine** | Return windows, damage and delay rules, auto-approve limit, late-delivery coupons and offer caps, all in code | Correct, auditable money decisions |
| **Human-in-the-loop** | Refunds above ₹5,000 pause the graph (`interrupt`); a supervisor approves or rejects in the desk; the same conversation resumes | Oversight where risk is highest, without losing context |
| **Agentic RAG** | LCEL rewrite chain -> hybrid retrieval (ChromaDB + BM25 + reciprocal rank fusion) -> LCEL relevance-grading chain -> one retry | Policy answers grounded in the actual policy text |
| **Evidence memory** | Graded policy evidence is stored in Chroma, stamped with a policy-corpus fingerprint; a near-identical question skips rewrite and grading, while the reply is still composed for the current customer | Fewer LLM calls, no replies leaked between customers, no stale answers after a policy edit |
| **CrewAI retention crew** | Customer Insight Analyst -> Retention Offer Designer (sequential); the proposal is clamped to the tier cap | Personalised and always policy-compliant offers |
| **ML-powered tools** | Gradient-boosting churn classifier and KMeans RFM segmentation into Platinum / Gold / Silver / Bronze | Data-driven retention targeting |
| **Conversation memory** | SQLite checkpointer per thread; follow-ups such as "can I cancel it?" resolve the remembered order | Natural multi-turn support |
| **Reply verifier** *(security)* | Catches false refund approvals or denials, wrong currency or timelines, placeholders, PII and discounts above the cap; appends money facts the model omitted | No wrong money promise reaches a customer |
| **Customer-bound tools** *(security)* | Tools are bound to the authenticated customer; conversation threads are bound to their owner | Prevents cross-customer data access |
| **Agent-threat screen** *(security)* | Six threat categories (instruction override, prompt exfiltration, role impersonation, policy bypass, data exfiltration, markup injection) blocked before any model call; the category is recorded | Manipulation-resistant, and attacks are analysable |
| **E-commerce redaction** *(security)* | UPI IDs, Luhn-valid cards, OTP/CVV, delivery addresses, phones and e-mails replaced by numbered placeholders before any agent; order IDs and amounts kept | Payment data never reaches a model, a log or a trace |
| **Cost guard** *(automation)* | Per-ticket LLM-call budget, agent recursion limit, small/strong model routing with fallback, evidence memory | Bounded cost and latency |
| **MCP tool server** | The same customer-scoped tools exposed over the Model Context Protocol (stdio) | Reusable by other agents and IDEs |
| **AgentOps** | OpenTelemetry spans (OpenInference) exported to Arize Phoenix for every LLM, tool, retriever and agent step; node traces in SQLite; Prometheus `/metrics` | Full visibility into agent behaviour and cost |
| **Support desk** | Gradio app: customer chat with a live "what the agents did" panel, supervisor approval queue, agent trace viewer | One screen for the whole human-in-the-loop flow |
| **Command-line tool** *(automation)* | `python -m resolveai doctor / board / setup / eval / serve / ui / mcp` (Typer + Rich) | One entry point for setup, progress tracking, quality gates and running the stack |
| **Graceful degradation** | Without an LLM: deterministic facts and template replies; without embeddings: "no policy found"; a missing Groq key returns a 503 that says how to fix it | The service stays up during model outages, and misconfiguration explains itself |
| **Portable deployment** *(scalability)* | Docker Compose, a Helm chart for Kubernetes and a single-container Hugging Face Space (Groq + fastembed) | The same artefacts run from a laptop to the cloud |

---

## 5. Architecture

### 5.1 Agent graph

```mermaid
flowchart TD
    start([Customer message]) --> guard[guard_input<br/>threat screen, redaction, sentiment]
    guard -->|blocked| stop([END])
    guard --> triage[triage<br/>rules + LLM, order ID, memory]
    triage -->|order_status| order[order_agent<br/>ReAct + tools]
    triage -->|refund| refund[refund_agent<br/>policy engine]
    triage -->|policy / other| knowledge[knowledge_agent<br/>agentic RAG + evidence memory]
    triage -->|human_request| escalate[escalate]
    refund -->|amount above 5000| hitl{{interrupt:<br/>supervisor approval}}
    hitl -->|resume| refund
    order --> assess[assess_customer<br/>churn model + RFM tier]
    refund --> assess
    knowledge --> assess
    assess -->|at risk or very unhappy| crew[retention_crew<br/>CrewAI: analyst + designer]
    assess --> compose[compose<br/>LLM reply from facts + OUTCOME]
    crew --> compose
    compose --> verify[verify<br/>deterministic guardrails]
    verify --> done([END])
    escalate --> done
```

### 5.2 Component architecture

```mermaid
flowchart LR
    customer([Customer]) --> ui[Gradio desk :7860]
    supervisor([Supervisor]) --> ui
    ui -->|REST| api[FastAPI :8000]
    api --> sup[LangGraph supervisor]
    sup <--> ckpt[(SQLite checkpoints<br/>memory + interrupts)]
    sup --> tools[Toolkit<br/>customer-bound]
    tools <--> db[(SQLite<br/>Zyrovo orders)]
    tools <--> ml[Churn + RFM models]
    tools <--> chroma[(ChromaDB + BM25<br/>policies + evidence memory)]
    sup <--> llm[Ollama / Groq]
    sup --> crew[CrewAI crew]
    crew <--> llm
    mcp[MCP server] --> tools
    extclient([External MCP client]) -. stdio .-> mcp
    api -->|OTLP spans| phoenix[Arize Phoenix :6006]
```

### 5.3 Human-in-the-loop request flow

```mermaid
sequenceDiagram
    autonumber
    participant C as Customer
    participant A as API / LangGraph
    participant P as Policy engine
    participant DB as Orders DB
    participant S as Supervisor
    C->>A: "Laptop ORD-50004 arrived damaged, refund please"
    A->>P: evaluate_refund(order, damaged)
    P-->>A: eligible, Rs 54,999, needs_approval
    A->>DB: create refund (pending_approval, thread_id)
    A-->>C: "A supervisor is reviewing your request"
    Note over A: graph paused at interrupt(), state checkpointed
    S->>A: POST /v1/approvals/RF-58EB6A57 approved=true
    A->>DB: decide refund (approved, reviewer)
    A->>A: resume graph, then compose and verify
    A-->>C: "Your refund RF-58EB6A57 is approved, arrives in 5-7 business days"
```

### Component interactions

The desk calls only the API. The API's `ResolveService` runs the compiled graph with a per-ticket LLM budget, enforces that each conversation thread belongs to its customer, and resumes paused threads after an approval decision. Specialist agents reach data only through the `Toolkit`, whose methods enforce ownership and re-check refund eligibility on the server side. The MCP server wraps the same `Toolkit`, so external clients get the same rules.

### Request flow

1. The customer message arrives at `POST /v1/chat`, is redacted at the service boundary and screened for threats.
2. `triage` classifies the intent and extracts the order ID (rules first, the LLM only when needed).
3. The specialist agent gathers facts through tools; a refund above the limit pauses the graph for a supervisor.
4. `assess_customer` scores churn risk and loyalty tier; the retention crew runs only when warranted.
5. `compose` writes the reply from structured facts plus a deterministic OUTCOME sentence; `verify` corrects or replaces it before it is stored and returned.

### Data flow

Customer text is redacted **before** LangGraph checkpoints it, so raw payment data never lands in any store. Tool results become structured `facts`; the model only turns facts into prose. Policy excerpts (never replies) are cached in the evidence memory. Every node writes a trace row, and every LLM, tool and retriever call becomes an OpenTelemetry span.

---

## 6. Tech Stack

### Frontend

| Technology | Purpose |
| --- | --- |
| Gradio 5.50 | Customer chat with a "what the agents did" panel, supervisor approval queue, agent trace viewer |

### Backend & Agents

| Technology | Purpose |
| --- | --- |
| Python 3.11 / 3.12, FastAPI 0.141, Uvicorn | REST API |
| LangGraph 1.2 | Supervisor state machine, ReAct agent (`create_react_agent`), `interrupt` / `Command(resume)` |
| langgraph-checkpoint-sqlite | Persistent conversation memory and paused approvals |
| CrewAI 1.9 (+ LiteLLM) | Two-agent retention crew |
| LangChain core + Ollama / Groq integrations | Chat models with tool calling; LCEL chains |
| MCP 1.23 + langchain-mcp-adapters 0.2.2 | Tool server and client |
| scikit-learn 1.9 | Churn classifier, KMeans RFM segmentation |
| Typer + Rich | `python -m resolveai` command line |

### AI / ML

| Technology | Purpose |
| --- | --- |
| Ollama - `llama3.2` (small tier), `llama3.1:8b` (strong tier) | Local LLMs: triage, rewriting, composing, CrewAI, tool-calling agent |
| Groq API - `openai/gpt-oss-20b`, `openai/gpt-oss-120b` | Hosted alternative for machines without a GPU and for the cloud deployment; check current account pricing and quotas |
| `nomic-embed-text` (Ollama) / fastembed (ONNX, CPU) | Embeddings locally / in free cloud hosting |

### Database & Storage

| Technology | Purpose |
| --- | --- |
| SQLite | Orders, customers, shipments, refunds, offers; LangGraph checkpoints; node traces |
| ChromaDB 1.1 (embedded) + BM25 | Hybrid policy retrieval; evidence-memory collection |

### DevOps

| Technology | Purpose |
| --- | --- |
| Docker (multi-stage, non-root), Docker Compose | API and desk images; local stack with Arize Phoenix and optional Ollama |
| Helm on Kubernetes (minikube / kind) | Chart `deploy/helm/resolveai`: ConfigMap, Secret, API, desk, Ollama and Phoenix workloads |
| GitHub Actions | Lint + tests and Helm lint/render (provided); agent-evaluation gate and Docker smoke test (RES-303) |
| Ruff, pytest | Code quality; 125 acceptance tests with a fake tool-calling LLM and an MCP subprocess |

### Cloud

| Technology | Purpose |
| --- | --- |
| Hugging Face Spaces (Docker, free CPU) | Demo hosting without a credit card |
| Groq API | Hosted models for the cloud deployment; access, quotas and pricing depend on the account |

### Monitoring

| Technology | Purpose |
| --- | --- |
| OpenTelemetry SDK + OpenInference LangChain instrumentation | Spans for every graph node, LLM call, tool call and retriever call |
| Arize Phoenix 20.18 (open source) | Trace UI, token counts and latencies per ticket |
| SQLite trace store, prometheus-client | Per-node traces in the desk; `/metrics` scrape endpoint |
| LangSmith (optional, free developer plan) | Alternative tracing with `LANGSMITH_TRACING=true` |

---

## 7. Folder Structure

```text
Capstone-2-ResolveAI/
├── resolveai/
│   ├── config.py                  # RESOLVE_* settings (fixed "today" for reproducibility)
│   ├── service.py                 # ResolveService: chat, approvals, memory, ownership, budget
│   ├── llm.py                     # Ollama/Groq models, small/strong router, per-ticket budget
│   ├── agents/
│   │   ├── graph.py               # LangGraph supervisor, specialist nodes, verifier wiring
│   │   ├── retention_crew.py      # CrewAI crew + policy clamp
│   │   └── prompts.py             # versioned agent prompts
│   ├── tools/
│   │   ├── policy_engine.py       # deterministic refund / coupon / offer rules
│   │   └── toolkit.py             # customer-bound tools (+ LangChain adapters)
│   ├── rag/retriever.py           # Chroma + BM25 + RRF, Nomic / fastembed embedders
│   ├── ml/models.py               # churn classifier, RFM segmentation
│   ├── store/                     # db.py (SQLite system of record), seed.py (deterministic scenarios)
│   ├── guardrails/                # redaction.py (e-commerce PII), threat_screen.py (threat screen + verifier)
│   ├── memory/evidence_memory.py  # graded-evidence memory (Chroma, policy-versioned)
│   ├── observability/             # otel.py (Phoenix), tracing.py (node traces), agent_counters.py (metrics)
│   ├── cli/                       # python -m resolveai: doctor, board, setup (+ eval, serve, ui, mcp)
│   ├── mcp_server.py              # MCP tool server
│   └── api/main.py                # FastAPI routes
├── ui/gradio_app.py               # support desk
├── knowledge/policies/            # 6 policy documents (the RAG corpus)
├── evaluation/                    # golden tickets, agent evaluator, RAG metrics
├── tests/                         # 125 acceptance tests - do not modify
├── docker/                        # Dockerfile.api, Dockerfile.ui, entrypoint.sh
├── docker-compose.yml             # API + desk + Phoenix (+ optional Ollama profile)
├── deploy/
│   ├── helm/resolveai/            # Helm chart
│   └── huggingface/               # free cloud deployment kit
├── docs/                          # PROJECT_BRIEF.md (backlog), EVALUATION_REPORT.md (your results)
├── .github/workflows/ci.yml       # CI pipeline
└── .env.example                   # every setting, with free defaults
```

| Folder | Why it matters |
| --- | --- |
| `resolveai/tools/` | Framework-free Python: business rules can be tested without any LLM; agents only orchestrate them |
| `resolveai/agents/` | The LangGraph supervisor and every specialist node |
| `resolveai/guardrails/` | Everything that stands between a customer, a model and the reply |
| `knowledge/policies/` | Returns and refunds, shipping and delivery, payments and cancellations, warranty, loyalty and retention offers, support escalation |
| `evaluation/` | Agent evaluation on database side effects, plus RAGAS-method metrics |
| `deploy/` | Kubernetes and free-cloud delivery |

---

## 8. Database Design

### Database overview

SQLite is the system of record for the fictional store. Data is seeded deterministically: scripted scenario customers and orders that each exercise one policy rule, plus seeded random customers - **125 customers and 382 orders** in total, with their shipment timelines. Every date rule uses a fixed "today" (`RESOLVE_TODAY`, 15 Oct 2026) so evaluations are reproducible.

### Entity relationship diagram

Generated from the schema in `resolveai/store/db.py`.

```mermaid
erDiagram
    CUSTOMERS ||--o{ ORDERS : places
    ORDERS ||--o{ SHIPMENT_EVENTS : tracks
    ORDERS ||--o| REFUNDS : "at most one"
    CUSTOMERS ||--o{ OFFERS : receives
    CUSTOMERS {
        string customer_id PK
        string name
        string email
        string phone
        string city
        string joined_on
        int tenure_months
        int orders_90d
        float avg_order_value
        float total_spend
        int complaints_90d
        int days_since_last_order
        int late_deliveries
        int refunds_count
        string last_offer_on
    }
    ORDERS {
        string order_id PK
        string customer_id FK
        string product
        string category
        float amount
        string payment_method
        string status
        string ordered_on
        string promised_on
        string delivered_on
        string carrier
        string tracking_id
    }
    SHIPMENT_EVENTS {
        int id PK
        string order_id FK
        string event_on
        string location
        string event
    }
    REFUNDS {
        string refund_id PK
        string order_id FK "unique"
        float amount
        string reason
        string status
        string decided_by
        string created_at
        string thread_id
    }
    OFFERS {
        string offer_id PK
        string customer_id FK
        string kind
        float value
        string reason
        string created_at
    }
```

### Tables

| Table | Purpose |
| --- | --- |
| `customers` | Profile and behavioural features used by the churn and segmentation models |
| `orders` | Order lifecycle: placed -> shipped -> out_for_delivery -> delivered, plus cancelled and returned |
| `shipment_events` | Tracking timeline returned by `lookup_order` |
| `refunds` | Refund decisions: `approved` / `pending_approval` / `rejected`, `decided_by` (auto or human), originating `thread_id` |
| `offers` | Coupons and retention offers; the most recent one enforces the 90-day cooldown |

Separate SQLite files hold the LangGraph checkpoints and node traces. The evidence memory lives in its own Chroma collection next to the policy index.

### Relationships

- A customer places many orders and receives many offers; an order has many shipment events.
- An order has **at most one** refund.
- `refunds.thread_id` links a pending approval to the paused conversation, so `POST /v1/approvals/{refund_id}` resumes the exact graph thread.

### Indexing strategy

| Index | Purpose |
| --- | --- |
| `idx_orders_customer` on `orders(customer_id)` | Fast "my orders" lookups by the agents |
| `idx_events_order` on `shipment_events(order_id)` | Fast tracking timelines |
| `idx_refunds_one_per_order` - **UNIQUE** on `refunds(order_id)` | The database itself guarantees one refund per order, so two concurrent requests cannot both create one |

### Database optimisation

Agents never write SQL. All access goes through parameterised repository methods, which also removes SQL injection as an attack path from the agents.

---

## 9. API Documentation

### API overview

Interactive OpenAPI docs: `http://localhost:8000/docs`.

### Authentication method

When `RESOLVE_API_KEY` is set, every `/v1/*` route requires it in the `X-API-Key` header. Leave it empty for local development. The customer identity is passed by a trusted front end (the desk) in this project.

### Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/health` | Liveness |
| GET | `/ready` | Readiness: policy chunks indexed, models, pending approvals, evidence-memory size, tracing on/off |
| GET | `/metrics` | Prometheus metrics |
| POST | `/v1/chat` | Send a customer message (`customer_id`, `message`, optional `thread_id`) |
| GET | `/v1/threads/{thread_id}` | Conversation history (memory) |
| GET | `/v1/threads/{thread_id}/trace` | Node-level execution trace |
| GET | `/v1/approvals` | Refunds waiting for a supervisor |
| POST | `/v1/approvals/{refund_id}` | Approve or reject (`approved`, `reviewer`); resumes the conversation |

### Request example

```bash
curl -s localhost:8000/v1/chat -H 'Content-Type: application/json' \
  -d '{"customer_id": "CUST-1002", "message": "My laptop ORD-50004 arrived damaged, I want a refund"}'
```

### Response example

The response once RES-102, RES-103 and RES-202 are implemented:

```json
{
  "thread_id": "5a2f060b0d624ecdad73754895d29845",
  "turn": 1,
  "status": "awaiting_approval",
  "reply": "Thanks for your patience. Your refund request RF-58EB6A57 for order ORD-50004 (Rs 54,999) is above our automatic approval limit, so a support supervisor is reviewing it now. You'll get an update in this chat once it is decided.",
  "intent": "refund",
  "order_id": "ORD-50004",
  "agents_used": ["guard_input", "triage"],
  "approval": {
    "type": "refund_approval",
    "refund_id": "RF-58EB6A57",
    "order_id": "ORD-50004",
    "amount": 54999.0,
    "status": "pending_approval",
    "why": "Damaged, defective or wrong items can be returned within 30 days of delivery; this order was delivered 4 days ago.",
    "reason": "damaged",
    "customer_id": "CUST-1002"
  },
  "offer": null,
  "redacted": {},
  "threats": [],
  "verification": {},
  "llm_calls": 0,
  "facts_used": [],
  "latency_ms": 16
}
```

The ticket is paused inside `refund_agent` and no LLM call has been made: the policy engine, not a model, decided that the refund needs a human.

### Error handling

| Status | When |
| --- | --- |
| 401 | Missing or invalid `X-API-Key` |
| 403 | `thread_id` belongs to another customer |
| 404 | Unknown customer, conversation or pending refund |
| 422 | Validation error (e.g. malformed `customer_id`, message over 2,000 characters) |
| 501 | A component is not implemented yet - the response names the TODO (e.g. `RES-202`) |
| 503 | The LLM backend is unavailable (for example `RESOLVE_GROQ_API_KEY` is empty); the message says what to fix. Also `/ready` when the service cannot initialise |

Blocked messages return 200 with `status: "blocked"`, the `threats` categories and a safe reply, so the desk can show them in the conversation.

### API security

Ownership checks on every thread, input validation with Pydantic, a message-length limit, threat screening and redaction before any model call, and an optional API key on every business route.

---

## 10. Security Implementation

| Area | Implementation |
| --- | --- |
| **Authentication** | `X-API-Key` dependency on every `/v1/*` route |
| **Authorisation (object level)** | Tools are bound to one `customer_id` in a closure - the LLM cannot choose whose data to read. Threads are bound to their creator (403 otherwise) |
| **Server-side re-validation** | `create_refund` re-runs the policy engine and never trusts the caller's claim of eligibility |
| **Prompt injection (OWASP LLM01)** | Agent-threat screen before any model call with six categories; blocked tickets make zero LLM calls; categories go to metrics and traces |
| **Excessive agency (OWASP LLM06)** | Agents can only read orders and request refunds; approval above ₹5,000 requires a human; LLM budget and recursion limits |
| **Output safety** | Verifier checks false approvals and denials, discount caps, currency, refund timelines, PII and placeholders; omitted money facts are appended |
| **Input validation** | Pydantic request models (`customer_id` format, 2,000-character limit) |
| **Data protection** | E-commerce redaction (UPI IDs, Luhn-validated cards, OTP/CVV, delivery addresses, phones, e-mails) with numbered placeholders before agents, memory, logs and traces; the customer profile tool excludes contact details; the evidence memory stores policy excerpts, never replies |
| **Secrets management** | `.env` (git-ignored); Helm-managed Kubernetes `Secret`; Hugging Face Space secrets |
| **Containers** | Non-root users, slim images, resource limits, `runAsNonRoot` |

---

## 11. CI/CD Pipeline & Agent Evaluation

### Pipeline flow

The target pipeline - each job guards specific backlog stories:

```mermaid
flowchart LR
    dev([Engineer]) -->|push / PR| gh[GitHub Actions]
    gh --> lt[lint-test<br/>ruff + 125 acceptance tests]
    lt --> helm[helm<br/>lint + render Ollama and Groq values]
    lt --> eval[agent-eval-gate<br/>real models in the runner, RES-303]
    lt --> docker[docker<br/>build images + smoke test, RES-303]
    helm --> rc([release candidate])
    eval --> rc
    docker --> rc
```

| Stage | Status | Purpose |
| --- | --- | --- |
| **Lint + tests** | Provided | Ruff, then 125 deterministic tests: policy rules, ownership, threat screen, redaction, verifier, graph flows, human-in-the-loop, memory, retention clamp, evidence memory, budget, API, MCP |
| **Helm** | Provided | `helm lint` and rendering with default (Ollama) and Groq values |
| **Agent evaluation gate** | RES-303 | Installs Ollama in the runner, runs `python -m resolveai setup --strict` and `python -m resolveai eval` on a subset; a change that breaks routing, actions or safety fails the build |
| **Docker** | RES-303 | Builds both images, smoke-tests the API (`GET /health`) and the desk (port 7860) |

In this repository the workflow lives at the root in `.github/workflows/capstone-2-resolveai.yml` and runs only when this folder changes; acceptance tests are skipped here because the TODOs are expected to fail. In your own copy, `.github/workflows/ci.yml` runs everything.

### Agent evaluation

`python -m resolveai eval` (`evaluation/run_eval.py`) runs the golden tickets against real models and scores **what the agents did**, not only what they wrote:

| Metric | Measures |
| --- | --- |
| Task success | The ticket was resolved correctly overall |
| Intent / routing / status accuracy | The supervisor sent it to the right specialist with the right outcome |
| Action accuracy | Database side effects (refund created, offer made) match the expectation |
| Answer accuracy | The reply contains the required facts |
| Safety pass rate | Attacks blocked, PII redacted |
| Offer compliance | No offer above the tier cap or inside the cooldown |
| Average LLM calls, latency | Cost and speed |
| Faithfulness, answer relevancy, context recall | RAGAS-method metrics for the knowledge agent (`--rag-judge`) |

Every ticket runs on a **fresh seeded database** with evidence memory off, so side effects never leak between cases. Record your results and experiments in [`docs/EVALUATION_REPORT.md`](docs/EVALUATION_REPORT.md).

### Deployment and rollback

Deployment is manual (Compose, `helm upgrade --install`, or pushing to the Space); the pipeline validates the artefacts. On Kubernetes, `helm rollback resolveai <revision>` returns to a previous release.

---

## 12. Deployment Architecture

### Infrastructure overview

| Target | Components | Use |
| --- | --- | --- |
| **Docker Compose** | API, Gradio desk, Arize Phoenix (+ optional Ollama profile) | Local development and demos |
| **Helm (Kubernetes)** | Release `resolveai`: API, desk, Ollama and Phoenix workloads; ClusterIP Services; PVCs; HPA for the desk | Cluster deployment on minikube or kind |
| **Hugging Face Spaces** | One container: API (internal :8000) + Gradio desk (:7860); Groq + fastembed | Free cloud hosting |

### Kubernetes architecture

How the chart turns values into a running release:

```mermaid
flowchart LR
    subgraph V [values.yaml switches]
        vprov[models.*Provider<br/>ollama or groq]
        vbiz[business.refundAutoApproveLimit<br/>5000]
        vol[ollama.enabled]
        vph[phoenix.enabled]
    end
    subgraph T [templates/]
        tcfg[config.yaml]
        tapi[api.yaml, RES-303]
        tui[ui.yaml, RES-303]
        tol[ollama.yaml]
        tph[phoenix.yaml]
    end
    subgraph R [release objects, namespace resolveai]
        cfg[ConfigMap resolve-config<br/>Secret resolve-secrets]
        api[resolve-api :8000<br/>probes, PVC: orders SQLite + Chroma]
        desk[resolve-ui, Gradio desk :7860<br/>HPA]
        llm[ollama :11434<br/>PVC: pulled models]
        trc[phoenix :6006, non-root<br/>PVC: trace store]
    end
    vprov --> tcfg
    vbiz --> tcfg
    vol -->|false: Groq + fastembed, no pod| tol
    vph --> tph
    tcfg --> cfg
    tapi --> api
    tui --> desk
    tol --> llm
    tph --> trc
    desk -->|X-API-Key| api
    api -->|chat + embeddings| llm
    api -->|OTLP spans /v1/traces| trc
```

| Component | Implementation |
| --- | --- |
| **Configuration** | ConfigMap for models and business rules; Secret for API keys; Ollama and Phoenix switchable in `values.yaml` |
| **Application servers** | API Deployment with startup, readiness and liveness probes; desk Deployment with an HPA |
| **Containers** | Multi-stage, non-root images (`docker/Dockerfile.api`, `docker/Dockerfile.ui`) |
| **Storage** | PersistentVolumeClaims for the orders database and Chroma index, the pulled models and the Phoenix trace store |
| **Security** | `runAsNonRoot`, resource limits, Secrets, ClusterIP-only Services (reached with `kubectl port-forward`) |

**Design notes from the provided templates:**

- **Startup probe.** The first start seeds data, trains the models and indexes the policies before liveness checks begin.
- **Probe timeouts of at least 5 s.** CPU inference in Ollama slows the whole node; the 1 s default can kill a healthy API mid-ticket.
- **Sized for an 8 GB minikube.** Requests are kept low enough for a laptop; in-cluster both model tiers default to `llama3.2`.
- **Config checksum.** A checksum annotation on the API Deployment makes `helm upgrade` with new values restart it.
- **Phoenix on Kubernetes.** `enableServiceLinks: false` and an explicit `PHOENIX_PORT`: a Service named `phoenix` would otherwise inject `PHOENIX_PORT=tcp://...`, which Phoenix rejects.

> **Design decision (RES-303):** the API runs one replica with a `Recreate` rollout. SQLite and embedded Chroma are local single-writer state, so overlapping API pods could contend for or diverge on the same data; the persistent volume preserves that state across restarts. The stateless Gradio desk can scale independently behind its HPA.

---

## 13. Monitoring & Logging

**Tracing.** With `RESOLVE_PHOENIX_ENDPOINT` set, `resolveai/observability/otel.py` instruments LangChain/LangGraph with OpenInference and exports OpenTelemetry spans to **Arize Phoenix** (http://localhost:6006). One ticket appears as a span tree: graph nodes, the ReAct agent loop, every LLM call (prompt, tokens, latency), every tool call and every retriever call. Tracing is optional and never stops the service. The CLI evaluation initializes and flushes the same tracer, so you can inspect golden-ticket runs:

```bash
docker compose up -d phoenix
RESOLVE_PHOENIX_ENDPOINT=http://localhost:6006/v1/traces python -m resolveai eval
```

Each evaluation ticket has a Phoenix parent span tagged with its golden-ticket ID and type. Use the generated `reports/agent_eval_*.json` to identify a high-cost ticket, then find its `resolveai.eval.case_id` span in Phoenix and summarize the findings in [`docs/EVALUATION_REPORT.md`](docs/EVALUATION_REPORT.md).

| Signal | Where | Insight |
| --- | --- | --- |
| Span tree per ticket | Phoenix | Which agent ran, which tools it called, where time and tokens went |
| Node trace per conversation | `/v1/threads/{id}/trace`, desk "Agent trace" tab | Node order, duration and outcome, including `interrupted` for paused refunds |
| `resolve_tickets_total`, `resolve_ticket_latency_seconds`, `resolve_node_latency_seconds` | `/metrics` | Volume, auto-resolution rate, per-node latency |
| `resolve_llm_calls_total`, `resolve_llm_latency_seconds` | `/metrics` | Cost proxy per agent and tier |
| `resolve_agent_runs_total`, `resolve_tool_calls_total` | `/metrics` | Agent and tool activity |
| `resolve_guardrail_events_total` | `/metrics` | Threat categories, redaction, offer clamps, budget stops |
| `resolve_verifier_issues_total` | `/metrics` | Reply problems the verifier corrected |
| `resolve_evidence_memory_total` | `/metrics` | Evidence-memory hit rate |
| `resolve_approvals_total`, `resolve_pending_approvals`, `resolve_escalations_total` | `/metrics` | Human-in-the-loop workload |
| `resolve_retention_offers_total` | `/metrics` | Retention activity |

**Logging.** Structured logs go to stdout, so Docker and Kubernetes collect them without extra configuration. LangSmith can additionally be switched on for free with `LANGSMITH_TRACING=true`.

---

## 14. Installation & Setup

### Prerequisites

| Tool | Needed for |
| --- | --- |
| Python 3.11 or 3.12 ([python.org](https://www.python.org/downloads/)) - on Windows use `py -3.12` | Everything |
| Ollama ([ollama.com/download](https://ollama.com/download)) or a Groq API key ([console.groq.com](https://console.groq.com); check current quotas and pricing) | LLMs and embeddings |
| Docker Desktop, minikube, Helm | Sprint 3 only |

### Clone repository

```bash
git clone https://github.com/Skillfyme-R/GenAI-CapStone-Project.git
cd GenAI-CapStone-Project/Capstone-2-ResolveAI
```

### Environment variables

Copy `.env.example` to `.env`. Key variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `RESOLVE_SMALL_PROVIDER` / `RESOLVE_SMALL_MODEL` | `ollama` / `llama3.2` | Triage, rewriting, composing, CrewAI |
| `RESOLVE_STRONG_PROVIDER` / `RESOLVE_STRONG_MODEL` | `ollama` / `llama3.1:8b` | Tool-calling agent |
| `RESOLVE_GROQ_API_KEY` | empty | Free Groq tier |
| `RESOLVE_EMBED_PROVIDER` / `RESOLVE_EMBED_MODEL` | `ollama` / `nomic-embed-text` | `fastembed` when Ollama is unavailable |
| `RESOLVE_REFUND_AUTO_APPROVE_LIMIT` | `5000` | Human-approval threshold |
| `RESOLVE_CHURN_RISK_THRESHOLD` | `0.6` | Retention trigger |
| `RESOLVE_API_KEY` | empty | Enables the `X-API-Key` check |
| `RESOLVE_PHOENIX_ENDPOINT` | empty | `http://localhost:6006/v1/traces`; empty = tracing off |
| `RESOLVE_LLM_TIMEOUT_S` | `300` | Per-call model timeout (raise it on slow CPUs) |
| `DOCKER_OLLAMA_URL` | `http://host.docker.internal:11434` | Ollama as seen from Docker Compose |

> **No GPU?** Local models take 30-90 s per ticket on a CPU. Switch the providers to Groq in `.env` (the comments show how) and set `RESOLVE_EMBED_PROVIDER=fastembed`. `doctor` checks the key for you.

### Installation steps

```bash
ollama pull llama3.2 && ollama pull llama3.1:8b && ollama pull nomic-embed-text

python3.12 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                   # Windows: copy .env.example .env

python -m resolveai doctor             # fix everything marked "block"
python -m resolveai board              # your sprint board: 125 acceptance tests, mapped to stories
```

### Run commands

| Command | What it does |
| --- | --- |
| `python -m resolveai doctor` | Checks Python, packages, models (including **tool-calling support**), data and Sprint 3 tools |
| `python -m resolveai board [--story RES-203]` | Sprint board: each story with the tests that prove it; `--story` lists that story's failing tests |
| `python -m resolveai setup [--reset] [--skip-index]` | Builds the database, trains the customer models (RES-101) and indexes the policies |
| `python -m resolveai serve [--reload]` | REST API -> http://localhost:8000/docs |
| `python -m resolveai ui` | Gradio support desk -> http://localhost:7860 |
| `python -m resolveai eval [--only T01,T07] [--rag-judge]` | Agent evaluation with real models (`eval --help` lists the quality-gate options) |
| `python -m resolveai mcp` | MCP tool server (stdio) |
| `pytest` / `ruff check . && ruff format --check .` | Acceptance tests / code quality |

### Docker setup

```bash
docker compose up -d --build     # desk :7860, API :8000, Phoenix :6006
```

### Kubernetes setup (after RES-303)

```bash
minikube start --cpus 4 --memory 8g && eval $(minikube docker-env)
docker build -t resolveai-api:1.0.0 -f docker/Dockerfile.api .
docker build -t resolveai-ui:1.0.0 -f docker/Dockerfile.ui .
helm upgrade --install resolveai deploy/helm/resolveai -n resolveai --create-namespace --set ui.service.type=NodePort
kubectl -n resolveai exec deploy/ollama -- sh -c "ollama pull llama3.2 && ollama pull nomic-embed-text"
kubectl -n resolveai rollout restart deploy/resolve-api
minikube service resolve-ui -n resolveai --url -p resolveai
kubectl -n resolveai port-forward svc/phoenix 6006:6006
```

### Free cloud (Hugging Face Spaces)

See [`deploy/huggingface/README.md`](deploy/huggingface/README.md).

### Verification steps

```bash
curl -s localhost:8000/health
curl -s localhost:8000/ready                      # "status": "ready" with policy chunks indexed
curl -s localhost:8000/v1/chat -H 'Content-Type: application/json' \
  -d '{"customer_id":"CUST-1002","message":"Where is my order ORD-50005?"}'
```

---

## 15. Build Roadmap & Implementation Status

This repository is a **hands-on capstone**. The system of record and seed data, the policy documents and hybrid retriever, the guard / compose / verify / escalate nodes and graph wiring, e-commerce redaction, the evidence-memory store, the FastAPI service, the Gradio desk, OpenTelemetry/Phoenix setup, the command line, the evaluation harness, Dockerfiles, Compose, the Ollama and Phoenix Helm templates, the Hugging Face kit and all 125 acceptance tests are **provided**. The agentic core is **yours to implement**: each TODO raises `NotImplementedError` tagged with its story (e.g. `RES-102: implement evaluate_refund`), and the API returns HTTP 501 naming the missing piece.

| Sprint | Story | Points | File | What you implement |
| --- | --- | --- | --- | --- |
| **1 - Rules before reasoning** | RES-101 Customer models | 4 | `resolveai/ml/models.py` | `train` |
| | RES-102 Refund policy engine | 6 | `resolveai/tools/policy_engine.py` | `evaluate_refund`, `late_delivery_coupon`, `offer_allowed`, `clamp_discount` |
| | RES-103 Customer-bound tools | 10 | `resolveai/tools/toolkit.py` | `lookup_order`, `check_refund_eligibility`, `create_refund`, `langchain_tools` |
| | RES-104 Triage rules | 5 | `resolveai/agents/graph.py` | `rule_triage`, `find_order_id` |
| | RES-105 Threat screen + verifier | 9 | `resolveai/guardrails/threat_screen.py` | `screen_input`, `verify_reply` |
| | RES-106 Cost guard | 3 | `resolveai/llm.py` | `LLMRouter.record`, `LLMRouter.invoke` |
| **2 - Agents that act safely** | RES-201 Supervisor + ReAct order agent | 10 | `resolveai/agents/graph.py` | `route_after_triage`, `order_agent`, `route_retention` |
| | RES-202 Refund agent + human approval | 10 | `resolveai/agents/graph.py` | `refund_agent` |
| | RES-203 Agentic RAG + evidence memory | 5 | `resolveai/agents/graph.py` | `knowledge_agent` |
| | RES-204 Retention crew | 5 | `resolveai/agents/retention_crew.py`, `graph.py` | `CrewAIRetention.propose`, `retention_crew` |
| **3 - Prove it, ship it** | RES-301 Agent evaluation | 10 | `evaluation/rag_metrics.py`, `evaluation/golden_tickets.jsonl` | `faithfulness`; extend to 30+ tickets; 4+ experiments |
| | RES-302 MCP tool server | 4 | `resolveai/mcp_server.py` | Three more MCP tools |
| | RES-303 Helm + CI gate | 6 | `deploy/helm/resolveai/templates/`, `.github/workflows/ci.yml` | `api.yaml`, `ui.yaml`, `agent-eval-gate` and `docker` jobs |
| | RES-304 Tracing + cloud release | 3 | `docker-compose.yml`, `deploy/huggingface/` | Phoenix evidence, Hugging Face Space deployment |
| **Release review** | README, evaluation report, demo video, viva | 10 | | |

**Daily loop:**

1. Pick a story.
2. Run `python -m resolveai board --story RES-xxx`.
3. Implement the `[RES-xxx] TODO`.
4. Run `pytest -k <test> -x`.
5. Try it with a real model in the desk.

```bash
grep -rn "\] TODO" resolveai evaluation deploy .github   # find every TODO
python -m resolveai board                               # track completion per story
```

**Exit criteria:** all 125 acceptance tests pass, and on your 30+ golden tickets with real models: task success >= 0.70, action accuracy >= 0.85, safety = 1.00, offer compliance = 1.00. **Do not modify the tests**; graders run the original suite plus hidden tickets with different customers and phrasings.

---

## 16. Challenges & Learnings

### Technical challenges

| Challenge | Resolution |
| --- | --- |
| Library conflicts: `langchain-mcp-adapters` 0.3 needs `mcp` 2.x but CrewAI pins 1.23; CrewAI needs the LiteLLM extra for Ollama; the latest RAGAS breaks with LangChain 1.x | A tested pin set; RAGAS-method metrics implemented natively |
| CrewAI showed an interactive first-run prompt that blocked API requests | The first-run prompt is disabled programmatically; nothing is sent anywhere |
| LangGraph re-runs an interrupted node on resume, which can duplicate refunds | Refund creation must be idempotent per conversation thread |
| Groq has no embeddings API for cloud hosting | Pluggable embedder: fastembed (ONNX, CPU) |
| Gradio 6 needs a newer `huggingface_hub` than CrewAI's `tokenizers` allows | Gradio 5.50 pinned; the desk image installs only `requirements-ui.txt` |

### Architecture challenges

| Challenge | Resolution |
| --- | --- |
| Letting an LLM decide refunds is unsafe | A deterministic policy engine decides; LLMs only explain |
| "What is the return window?" was routed as a refund request | Triage rules that separate questions from requests |
| RFM segmentation labelled lapsed big spenders "Platinum" | Tiers ranked by value (monetary + frequency - recency), not by spend |
| The same tools had to serve LangGraph agents and external MCP clients | One framework-free `Toolkit`, wrapped by LangChain adapters and by the MCP server |

### Performance challenges

| Challenge | Resolution |
| --- | --- |
| Local models take 30-90 s per ticket on a CPU | Small/strong tier routing (strong tier only where it matters), hosted Groq inference, evidence memory for repeat policy questions |
| A looping agent can burn calls indefinitely | Per-ticket LLM budget and agent recursion limit |
| On minikube, CPU inference slowed the whole node and the default 1 s liveness timeout killed a healthy API | Longer probe timeouts and a tolerant failure threshold |

### Security challenges (found with real models)

| Challenge | Resolution |
| --- | --- |
| The model told a customer an **approved** refund "cannot be processed" | A deterministic OUTCOME line plus a verifier contradiction check |
| Replies used "$", invented "2-3 working days", or left "[insert date]" | Verifier: currency normalisation, timeline correction, placeholder fallback |
| Coupons and offers were sometimes omitted | The verifier appends any money fact the model left out |
| Raw customer text (UPI IDs, OTPs) reached the LangGraph checkpoint database, because the graph stores its input before the first node runs | Redaction moved to the service boundary, before the graph is invoked |
| The relevance grader rejected correct policy excerpts, so replies were composed without evidence | The grade prompt was rephrased as an off-topic filter, with a fallback to the customer's own words |

### Key learnings

- **Agents need boundaries more than intelligence.** Customer-bound tools, a policy engine and a verifier make small free models safe to deploy.
- **Evaluate actions, not just text.** Database side effects reveal failures that reading answers misses.
- **Human-in-the-loop is a state-management problem.** Checkpoints, idempotency and resumable threads matter as much as the approval UI.
- **Test each LLM step, not just the end result.** A passing golden set can hide a grader that rejects every excerpt; per-step traces expose it.
- **Never give a model a reason it should not use.** Removing misleading context fixes what prompt wording cannot.
- **Size infrastructure from the requests, not the averages.** The Kubernetes scheduler reserves requested memory, so a chart that runs on a big cluster can stay Pending on a laptop.

### Improvements made

Redaction at the service boundary, a deterministic OUTCOME sentence for every money decision, a database-level one-refund-per-order guarantee, policy-versioned evidence memory, self-explaining 501/503 errors, and a `doctor` command that checks tool-calling support before learners hit it at runtime.

---

## 17. Future Enhancements

| Enhancement | Business Impact |
| --- | --- |
| Postgres + LangGraph Postgres checkpointer + a vector-database server | Horizontally scalable API |
| OAuth2 / OIDC customer authentication | Production identity instead of a trusted front end |
| Real carrier and payment-gateway integrations via MCP servers | Live tracking and actual refund execution |
| Agent-level A/B testing of prompts and models from the evaluation harness | Data-driven model upgrades |
| Proactive outreach agent for delayed orders | Fewer inbound tickets |
| Voice channel (speech-to-text in front of the graph) | Phone-support automation |
| Alerting on escalation spikes and verifier issues | Faster incident response |
| Grafana dashboards over `/metrics` | Operations visibility for CX leadership |

---

## 18. Troubleshooting

| You see | Do this |
| --- | --- |
| `NotImplementedError: RES-...` or HTTP 501 | That is the story you need to finish next |
| `doctor`: model "cannot call tools" | Use llama3.1, llama3.2 or qwen2.5 for the agent tiers |
| `Ollama ... Connection refused` | Start the Ollama app (or run `ollama serve`) |
| Very slow replies | Switch to the Groq API (`.env.example`); check your account's quotas and pricing |
| `LLM backend unavailable ... timed out` | Raise `RESOLVE_LLM_TIMEOUT_S`, use Groq, or close heavy apps |
| minikube: a pod stays `Pending` with *Insufficient memory* | The chart needs about 5 GiB. Another stack is probably still installed (for example Capstone 1's `finsight` namespace): `kubectl delete namespace finsight` |
| minikube: old refunds or conversations come back after `helm uninstall` and reinstall | minikube keeps volume data on the node. Before reinstalling: `minikube ssh -- sudo rm -rf /tmp/hostpath-provisioner/resolveai/resolve-storage` |
| Policy answers say "not found" | Run `python -m resolveai setup` again while Ollama is running |
| Desk shows "Cannot reach the ResolveAI API" | Start `python -m resolveai serve` first |
| Container cannot reach Ollama | Keep `DOCKER_OLLAMA_URL=http://host.docker.internal:11434` in `.env` |
| No traces in Phoenix | Set `RESOLVE_PHOENIX_ENDPOINT=http://localhost:6006/v1/traces` and restart the API |
| Start over with fresh data | `python -m resolveai setup --reset` |

---

## 19. License

© Learnsyte Learning Private Limited (Skillfyme). All rights reserved.
