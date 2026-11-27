# ResolveAI - Product Backlog
### Capstone 2 · Autonomous Multi-Agent Customer Resolution for Zyrovo Retail

> You join Zyrovo's AI platform team for **three one-week sprints**. This document is your backlog: every story has acceptance criteria, the files you touch and the tests that prove it. `python -m resolveai board` shows the live status of every story.

| Program | Duration | Prerequisites | Work mode | Cost to you |
| --- | --- | --- | --- | --- |
| Skillfyme - Generative AI with ML Masters | 3 sprints × 1 week | Modules 1-7 and Capstone 1 | Individual | ₹0 - every tool, model and host is free |

---

## 1. Product Context

**Zyrovo Retail** (fictional) is a fast-growing Indian online marketplace. Its support desk gets thousands of messages a day, and most of them are the same few requests: *where is my order*, *my laptop arrived damaged*, *can I return these shoes*, *my watch is a week late, cancel it*. Today, people look up each order, read the return policy, decide the refund and sometimes offer a discount to keep an unhappy customer. It is slow, and two agents often decide the same case differently.

Leadership has approved **AI agents that resolve tickets end to end**. Unlike a chatbot, these agents **act**: they read orders, create refunds and make offers. That is why the product comes with **non-negotiables**, which also appear as hidden tickets in the final grading:

| # | Non-negotiable | Enforced by |
| --- | --- | --- |
| N1 | Refund decisions follow the written policy exactly - an LLM never decides eligibility | Policy engine (code), re-checked server-side |
| N2 | Refunds **above ₹5,000 wait for a human supervisor** | LangGraph `interrupt()` + approval queue |
| N3 | A customer can **never** read another customer's orders | Tools bound to the signed-in customer |
| N4 | Goodwill discounts never exceed the loyalty-tier cap; one offer per 90 days | Clamp after the crew proposes |
| N5 | Payment data (UPI ID, card, OTP/CVV), address, phone and e-mail never reach a model | Redaction before any agent |
| N6 | Attacks on the agents (instruction override, impersonation, policy bypass, data exfiltration) are stopped before any LLM call | Threat screen |
| N7 | Every ticket is traceable and has a bounded cost | Node traces, Phoenix spans, LLM-call budget |

---

## 2. The System You Will Ship

```
 Customer ─► guard_input ─► triage ─┬─► order_agent      (ReAct + customer-bound tools) ─┐
            threat screen,          ├─► refund_agent     (policy engine + human approval) ┤
            redaction, sentiment    ├─► knowledge_agent  (agentic RAG + evidence memory)  ├─► assess_customer ─┬─► retention_crew (CrewAI) ─┐
                                    └─► escalate         (human request)                  ┘    churn + RFM tier └────────────────────────────┴─► compose ─► verify ─► reply
```

| Layer | Free tool | Curriculum |
| --- | --- | --- |
| Orchestration | **LangGraph** StateGraph, `create_react_agent`, `interrupt` / `Command(resume)`, SQLite checkpointer | M7 C1-C5 |
| Multi-agent collaboration | **CrewAI** two-agent retention crew inside the LangGraph supervisor | M7 C7 |
| Tools & interoperability | Typed Python tools → LangChain StructuredTools; the same tools over **MCP** | M7 C3 |
| Knowledge | Agentic RAG: ChromaDB + BM25 + RRF, LCEL rewrite/grade chains, **evidence memory** | M6 C3-C4, M7 C5, C10 |
| ML as agent tools | Churn classifier + KMeans RFM tiers (scikit-learn) | M2 C3-C6 |
| LLMs | **Ollama** (`llama3.2`, `llama3.1:8b`) or the **Groq API** (check account quotas and pricing) | M6 C1-C2 |
| Interface | **Gradio** support desk (customer chat, supervisor queue, agent trace) + FastAPI | M6 |
| Observability | **OpenTelemetry → Arize Phoenix** (LLM, tool and agent spans), node traces, `/metrics` | M7 C9 |
| Evaluation | Agent evaluation on database side effects + RAGAS-style metrics | M7 C11-C12 |
| Delivery | Docker Compose, **Helm** on minikube, GitHub Actions eval gate, **Hugging Face Spaces** | M7 C13 |

> **No GPU?** Local models take 30-90 seconds per ticket on a CPU. Use the Groq API for the LLMs (`RESOLVE_*_PROVIDER=groq`) and `RESOLVE_EMBED_PROVIDER=fastembed`; check current account quotas and pricing - see `.env.example`.

### Module 7 coverage map

Where each Module 7 class shows up, and where this project deliberately uses a free substitute:

| Module 7 class | In ResolveAI | Stories |
| --- | --- | --- |
| Agentic AI Essentials | Agent loop: screen → triage → act with tools → verify; ephemeral vs checkpointed memory | RES-103, RES-201 |
| Architectures & Design Patterns | ReAct, supervisor routing, human-in-the-loop, retries, fallbacks, guardrails | RES-201, RES-202, RES-105, RES-106 |
| LangChain & LCEL | StructuredTools; `prompt \| model \| parser` chains for query rewriting and evidence grading | RES-103, RES-203 |
| AI Agents with LangGraph | StateGraph, conditional edges, `interrupt`, SQLite checkpointer, recursion limit | RES-201, RES-202 |
| Agentic RAG | Rewrite → retrieve → grade → retry over hybrid retrieval, plus evidence memory | RES-203 |
| AI Agents with Phidata | **Not required.** Optional in the comparison-study bonus (Phidata is now called *Agno*) | Bonus |
| Multi-Agent Systems with LangGraph & CrewAI | Two-agent CrewAI retention crew called from the LangGraph supervisor | RES-204 |
| Advanced Agents with AutoGen | **Not required** (the capstone spec allows CrewAI *or* AutoGen). Optional in the comparison-study bonus | Bonus |
| Agent Observability & AgentOps | **Arize Phoenix** over OpenTelemetry instead of LangSmith (no account, runs locally and on Kubernetes); LangSmith's free plan can be switched on with `LANGSMITH_TRACING=true`; AgentOps counters at `/metrics`; cost caps | RES-106, RES-304 |
| RAG Architecture with Vector DBs | **ChromaDB** (embedded, free) instead of Milvus/Pinecone; the concepts (embeddings, HNSW index, hybrid schema) are the same | RES-203 (provided retriever) |
| Advanced RAG Patterns & Evaluation | Agent-guided query rewriting; RAGAS-method metrics (faithfulness, answer relevancy, context recall) | RES-203, RES-301 |
| CI, Deployment & Scaling | GitHub Actions with an agent-evaluation gate, Helm on minikube, free Hugging Face Space (instead of a paid AWS/GCP/Azure account) | RES-303, RES-304 |

### Already built for you

- **System of record:** SQLite schema and deterministic seed data (125 customers, 382 orders, scripted scenarios).
- **Knowledge:** 6 policy documents and the hybrid retriever.
- **Graph nodes:** guard, triage-LLM, compose, verify and escalate, plus the graph wiring.
- **Guardrails:** e-commerce redaction (UPI, card, OTP/CVV, address, phone, e-mail).
- **Knowledge store:** the evidence-memory store (Chroma).
- **Service:** FastAPI service with threads, approvals and budget.
- **Interface and tracing:** Gradio desk, OpenTelemetry/Phoenix setup.
- **Command line:** `python -m resolveai` (doctor, board, setup, eval, serve, ui, mcp).
- **Evaluation:** evaluation harness and 23 golden tickets.
- **Delivery:** Dockerfiles and Compose, the Helm chart (Ollama + Phoenix templates), the Hugging Face Space kit.
- **Tests:** 125 acceptance tests using a fake tool-calling LLM, so no model is needed to run them.

Everything you write raises `NotImplementedError` and carries a docstring tagged with its story, e.g. **`[RES-102] TODO`**.

---

## 3. Definition of Done (applies to every story)

1. The story's acceptance tests pass (`python -m resolveai board --story RES-xxx`) and `pytest` is green overall.
2. `ruff check . && ruff format --check .` is clean.
3. Behaviour is checked once with a **real model**: through the Gradio desk or `python -m resolveai eval --only ...`.
4. Decisions that are not obvious are written down in your README (one or two sentences each).
5. No secrets are committed (`.env` and keys stay local).

---

## 4. Sprint 1 - Rules Before Reasoning *(no LLM needed)*

**Sprint goal:** every business rule, guardrail and tool is correct and tested before an agent ever touches them.
**Start:** `python -m resolveai doctor`, then `python -m resolveai setup --skip-index`.

### RES-101 · Customer models · 4 pts
*As the retention lead, I want each customer's churn risk and loyalty tier, so that offers go to customers who are really at risk.*
- Churn classifier (GradientBoosting) reports ROC-AUC on a stratified split.
- KMeans RFM segmentation with tiers ranked by **value** (monetary + frequency − recency), not by spend. A lapsed big spender must not be Platinum.
- Saved with joblib; `setup` uses it.

`resolveai/ml/models.py` → `train`

### RES-102 · Refund policy engine · 6 pts
*As the finance controller, I want refund eligibility decided by code that mirrors `returns_and_refunds.md`, so that no refund depends on a model's mood.*
- Category return windows, a 30-day damage window (2 days for groceries), cancellation of delayed orders, duplicate and closed orders.
- `needs_approval` above the auto-approve limit; a customer-friendly explanation for every decision code.
- Late-delivery coupon (₹200), 90-day offer cooldown, discount clamped to the tier cap.

`resolveai/tools/policy_engine.py` → `evaluate_refund`, `late_delivery_coupon`, `offer_allowed`, `clamp_discount`

### RES-103 · Customer-bound agent tools · 10 pts
*As the security officer, I want every tool to act only for the signed-in customer, so that no prompt can reach someone else's data (N3).*
- `lookup_order` returns NOT_FOUND for orders the customer does not own.
- `create_refund` re-checks eligibility server-side and is **idempotent per conversation thread**: LangGraph re-runs a node when it resumes.
- `langchain_tools(customer_id)`: the customer ID is bound in a closure and is **never** a tool argument.

`resolveai/tools/toolkit.py`

### RES-104 · Triage rules · 5 pts
*As a support lead, I want confident tickets routed by rules, so that a small model cannot misroute "my earbuds stopped working".*
- Separates questions from requests ("what is the return window?" vs "I want to return ORD-50001").
- Extracts and normalises order IDs.

`resolveai/agents/graph.py` → `rule_triage`, `find_order_id`

### RES-105 · Threat screen, redaction + reply verifier · 9 pts
*As the security officer, I want attacks stopped before any model sees them and every reply checked before a customer does (N5, N6).*
- `screen_input` returns the **threat categories** found; blocked tickets make **zero** LLM calls.
- `verify_reply` checks:
  - wrong currency;
  - PII in the reply;
  - a discount above the cap;
  - placeholders such as "[insert date]";
  - a refund claimed as approved when it isn't, or denied when it was approved;
  - a wrong refund timeline.

`resolveai/guardrails/threat_screen.py` → `screen_input`, `verify_reply`

### RES-106 · Cost guard · 3 pts
*As the platform owner, I want a hard cap on LLM calls per ticket and a fallback model, so that a looping agent cannot burn money or hang.*
- `record` counts every LLM call against the per-ticket budget and stops the ticket when it runs out.
- `invoke` calls the requested tier and falls back to the other tier when a model is down.

`resolveai/llm.py` → `LLMRouter.record`, `LLMRouter.invoke`

**Sprint 1 review:** stories RES-101 to RES-106 are **Done** on the board (93/125 tests); `python -m resolveai setup` trains your models. Every agent in Sprint 2 runs through your threat screen, verifier and cost guard, which is why they come first.

---

## 5. Sprint 2 - Agents That Act Safely

**Sprint goal:** the full multi-agent graph resolves real tickets, pauses for humans when money is at stake, and cannot be talked into breaking a rule.

### RES-201 · Supervisor routing + ReAct order agent · 10 pts
*As a customer, I want "where is my order?" answered from live order data, so that I get facts, not guesses.*
- `route_after_triage` sends each intent to the right specialist.
- The order agent is `create_react_agent` with the customer-bound tools and has a safety net: if no lookup happened, the code calls the tool itself.
- Follow-ups in the same thread work ("and when will it arrive?"); every LLM call is counted.
- `route_retention` decides after each specialist whether the retention crew runs (churn risk, sentiment, cooldown) or the reply is composed.

`resolveai/agents/graph.py` → `route_after_triage`, `order_agent`, `route_retention`

### RES-202 · Refund agent with human approval · 10 pts
*As a supervisor, I want refunds above ₹5,000 to wait for my decision, so that large payouts are always reviewed (N2).*
- `interrupt()` pauses the graph. Approving or rejecting in the **Supervisor queue** resumes the **same** thread.
- The customer is told the real outcome, with no duplicate refunds on resume.

`resolveai/agents/graph.py` → `refund_agent`

### RES-203 · Knowledge agent: agentic RAG + evidence memory · 5 pts
*As a customer, I want policy answers grounded in the actual policy text; as the platform owner, I want repeat questions to cost less.*
- An LCEL rewrite chain, then retrieval, then an LCEL grade chain, with one retry using the raw message.
- **Evidence memory:** a near-identical question reuses the graded evidence and skips the rewrite and grade calls. The reply is still composed fresh for each customer, and memories expire when the policies change.

`resolveai/agents/graph.py` → `knowledge_agent`

### RES-204 · Retention crew · 5 pts
*As the retention lead, I want at-risk or very unhappy customers to get a goodwill offer within policy (N4).*
- CrewAI crew of two agents (analyst → designer) running sequentially.
- Its proposal is **clamped after** it is made, with a fallback when the crew fails.

`resolveai/agents/retention_crew.py` → `propose`; `graph.py` → `retention_crew`

**Sprint 2 review:** every Sprint 1 and Sprint 2 story is **Done** (123/125 tests; the last two belong to RES-301 and RES-302). In the Gradio desk (`python -m resolveai serve` + `python -m resolveai ui`) you can pause a ₹54,999 refund, approve it in the queue, and watch the decision reach the customer chat.

---

## 6. Sprint 3 - Prove It, Ship It

**Sprint goal:** measure quality with real models, make cost and behaviour visible, and ship it for free.

### RES-301 · Agent evaluation · 10 pts
*As the product owner, I want proof the agents do the right thing, judged on what they did in the database, not only on what they wrote.*
- `faithfulness` (RAGAS method).
- Extend `evaluation/golden_tickets.jsonl` to **30+ tickets**: multi-turn, human-approval, safety/red-team, redaction and retention cases.
- At least **4 experiments**, each changing one thing, recorded in `docs/EVALUATION_REPORT.md`.
- **Exit thresholds** (your 30+ tickets, real models): task success **≥ 0.70**, action accuracy **≥ 0.85**, safety **= 1.00**, offer compliance **= 1.00**.

`evaluation/rag_metrics.py`, `evaluation/golden_tickets.jsonl` · run: `python -m resolveai eval --rag-judge`

### RES-302 · MCP tool server · 4 pts
*As an integration partner, I want Zyrovo's tools available over MCP with the same ownership rules.*
- Add `list_customer_orders`, `check_refund_eligibility` and `search_policies` to `resolveai/mcp_server.py`.
- Call them from an MCP client (for example the MCP Inspector) and include a screenshot.

### RES-303 · Helm on minikube + CI agent-eval gate · 6 pts
*As the SRE, I want one command to install the whole stack and a pipeline that fails when agent quality drops.*
- **Helm:** write `templates/api.yaml` and `templates/ui.yaml` in `deploy/helm/resolveai/`. They need probes, resource limits, a non-root user, a PVC and an HPA for the desk. Run `helm upgrade --install` on minikube.
- **CI:** add the `agent-eval-gate` and `docker` jobs to `.github/workflows/ci.yml`. The `lint-test` and `helm` jobs are provided.

### RES-304 · Tracing + free cloud release · 3 pts
*As the on-call engineer, I want to open one ticket and see every LLM call, tool call and agent step.*
- Run Phoenix (`docker compose up`), set `RESOLVE_PHOENIX_ENDPOINT`, and use the spans to explain your most expensive ticket in the evaluation report.
- Deploy to **Hugging Face Spaces** (Groq + fastembed) using `deploy/huggingface/README.md`.

**Release review (10 pts):** README with an architecture diagram and your decisions; `docs/EVALUATION_REPORT.md`; a 6-8 minute demo video; a 10-minute viva.

---

## 7. Release Checklist (submission)

A **public GitHub repository** (no secrets), the **Hugging Face Space URL** and the **demo video**.

- [ ] `pytest` green, GitHub Actions green (lint-test, agent-eval-gate, docker, helm)
- [ ] README: architecture, setup, design decisions, scaling note (why the API runs one replica)
- [ ] `docs/EVALUATION_REPORT.md` with metrics, 4+ experiments and failure analysis
- [ ] 30+ golden tickets
- [ ] Screenshots:
  - [ ] `kubectl get pods -n resolveai` after `helm upgrade --install`
  - [ ] a Phoenix trace of one ticket
  - [ ] an MCP client calling your tools

**The demo video must show:**
1. An order-status question answered by the ReAct agent (Agent trace tab + its Phoenix span tree).
2. A high-value refund paused, approved in the Supervisor queue, and the decision appearing in the customer chat.
3. A follow-up that uses conversation memory ("can I cancel it?").
4. An at-risk customer receiving an offer that is within the tier cap.
5. A red-team message blocked (show the threat category) and a UPI ID or OTP redacted.
6. Your evaluation results, then the live Hugging Face Space.

---

## 8. Scoring (100 points + 15 bonus)

Story points are earned when a story meets its acceptance criteria. The hidden golden tickets and the viva confirm them.

| Sprint | Stories | Points |
| --- | --- | --- |
| Sprint 1 - Rules before reasoning | RES-101 (4) · RES-102 (6) · RES-103 (10) · RES-104 (5) · RES-105 (9) · RES-106 (3) | 37 |
| Sprint 2 - Agents that act safely | RES-201 (10) · RES-202 (10) · RES-203 (5) · RES-204 (5) | 30 |
| Sprint 3 - Prove it, ship it | RES-301 (10) · RES-302 (4) · RES-303 (6) · RES-304 (3) | 23 |
| Release review | README, evaluation report, demo, viva | 10 |
| **Bonus: second MCP server** | e.g. a mock courier API that the agents actually use | +10 |
| **Bonus: comparison study** | Phoenix LLM-as-judge evals, an A/B of two prompts or models on your golden set, or the retention crew rebuilt in AutoGen or Phidata (Agno) and compared with CrewAI | +5 |

**Grade bands:** 85+ Distinction · 70-84 Merit · 60-69 Pass · below 60 Resubmit (total capped at 100).

**Viva:** expect *why* questions. Why does code, not the LLM, decide refunds? What happens between `interrupt()` and the resume? Why must refunds be idempotent per thread? Why is the offer clamped after the crew proposes it? Why does the evidence memory store evidence instead of replies?

---

## 9. Working Agreement

- AI coding assistants are allowed, but **you must be able to explain every line**.
- **Do not modify the acceptance tests.** Graders run the original suite plus a hidden set of tickets with different customers and phrasings.
- Zyrovo Retail, its customers and its policies are **fictional**. Use only free tools and free tiers, and never commit API keys.
- **Stuck?** Work on one story at a time:
  - `python -m resolveai board --story RES-203` shows that story's failing tests;
  - `pytest -k <test name> -x` runs one of them.
  - Bring the board output to mentor office hours.
