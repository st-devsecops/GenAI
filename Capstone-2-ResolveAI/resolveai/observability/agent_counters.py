"""AgentOps counters (tickets, LLM calls, tools, approvals, guardrails) exposed at /metrics.

Phoenix (otel.py) is the main observability tool: it shows each ticket's span tree. These counters
are the aggregate view, in the plain text format any Prometheus-compatible collector can scrape.
"""

from prometheus_client import Counter, Gauge, Histogram

TICKETS = Counter("resolve_tickets_total", "Customer messages handled", ["intent", "status"])
NODE_LATENCY = Histogram(
    "resolve_node_latency_seconds", "Graph node latency", ["node"], buckets=(0.01, 0.1, 0.5, 1, 2, 5, 10, 20, 40, 80)
)
TICKET_LATENCY = Histogram(
    "resolve_ticket_latency_seconds", "End-to-end latency per message", buckets=(0.1, 0.5, 1, 2, 5, 10, 20, 40, 80, 160)
)
LLM_CALLS = Counter("resolve_llm_calls_total", "LLM calls", ["tier", "purpose"])
LLM_LATENCY = Histogram("resolve_llm_latency_seconds", "LLM call latency", ["tier"], buckets=(0.5, 1, 2, 5, 10, 20, 40, 80))
TOOL_CALLS = Counter("resolve_tool_calls_total", "Agent tool calls", ["tool", "result"])
AGENT_RUNS = Counter("resolve_agent_runs_total", "Specialist agent invocations", ["agent"])
APPROVALS = Counter("resolve_approvals_total", "Human-in-the-loop refund approvals", ["decision"])
PENDING_APPROVALS = Gauge("resolve_pending_approvals", "Refunds waiting for a human decision")
OFFERS = Counter("resolve_retention_offers_total", "Retention offers created", ["tier"])
ESCALATIONS = Counter("resolve_escalations_total", "Conversations handed to a human", ["reason"])
GUARDRAIL = Counter("resolve_guardrail_events_total", "Guardrail events", ["type"])
MEMORY = Counter("resolve_evidence_memory_total", "Evidence-memory lookups by the knowledge agent", ["result"])
VERIFY = Counter("resolve_verifier_issues_total", "Issues fixed by the reply verifier", ["issue"])
