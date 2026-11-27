"""ResolveService - the application layer used by the API, the UI, the evaluator and the tests."""

from __future__ import annotations

import sqlite3
import time
import uuid

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from resolveai.agents.graph import GraphDeps, build_graph
from resolveai.agents.retention_crew import CrewAIRetention
from resolveai.config import Settings, get_settings
from resolveai.guardrails.redaction import redact
from resolveai.llm import LLMRouter, start_budget
from resolveai.memory.evidence_memory import EvidenceMemory
from resolveai.observability import agent_counters as M
from resolveai.observability.tracing import TraceStore
from resolveai.store.db import Store
from resolveai.tools.toolkit import Toolkit


class ThreadOwnershipError(PermissionError):
    pass


class ResolveService:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        store=None,
        router=None,
        retriever=None,
        crew=None,
        memory=None,
        tracer=None,
        checkpointer=None,
    ):
        self.s = s = settings or get_settings()
        self.store = store or Store(s.db_path)
        if retriever is None:
            from resolveai.rag.retriever import PolicyRetriever

            retriever = PolicyRetriever.from_settings(s)
        self.retriever = retriever
        self.toolkit = Toolkit(self.store, s, retriever)
        self.router = router or LLMRouter.from_settings(s)
        self.tracer = tracer or TraceStore(s.trace_db)
        if checkpointer is None:
            s.checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
            checkpointer = SqliteSaver(sqlite3.connect(str(s.checkpoint_db), check_same_thread=False))
        if memory is None and s.memory_enabled:
            memory = EvidenceMemory.for_retriever(retriever, s)
        self.memory = memory
        deps = GraphDeps(
            s,
            self.store,
            self.toolkit,
            self.router,
            retriever,
            crew if crew is not None else CrewAIRetention(s),
            memory,
            self.tracer,
        )
        self.graph = build_graph(deps, checkpointer)
        M.PENDING_APPROVALS.set(len(self.store.pending_refunds()))  # survives restarts

    @staticmethod
    def _config(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 40}

    def _snapshot(self, thread_id: str) -> dict:
        return self.graph.get_state(self._config(thread_id)).values or {}

    # ------------------------------------------------------------------ chat
    def chat(self, customer_id: str, message: str, thread_id: str | None = None) -> dict:
        if not self.store.get_customer(customer_id):
            raise ValueError(f"Unknown customer '{customer_id}'")
        thread_id = thread_id or uuid.uuid4().hex
        previous = self._snapshot(thread_id)
        if previous and previous.get("customer_id") != customer_id:
            raise ThreadOwnershipError("This conversation belongs to another customer")
        if self.graph.get_state(self._config(thread_id)).next:
            return self._response(thread_id, time.perf_counter(), [], note="awaiting_approval")
        calls = start_budget()
        started = time.perf_counter()
        # Redact HERE, before the graph: LangGraph checkpoints its input, so raw UPI IDs, cards or OTPs
        # passed into invoke() would be stored in checkpoints.sqlite even though guard_input redacts later.
        masked = redact(message)
        self.graph.invoke(
            {
                "thread_id": thread_id,
                "turn": previous.get("turn", 0) + 1,
                "customer_id": customer_id,
                "message": masked.text,
                "redactions": masked.found,
            },
            self._config(thread_id),
        )
        return self._response(thread_id, started, calls)

    def _response(self, thread_id: str, started: float, calls: list, note: str | None = None) -> dict:
        snap = self.graph.get_state(self._config(thread_id))
        v = snap.values or {}
        pending = [i.value for t in snap.tasks for i in (t.interrupts or [])]
        if pending:
            p = pending[0]
            status = "awaiting_approval"
            reply = (
                f"Thanks for your patience. Your refund request {p['refund_id']} for order {p['order_id']} "
                f"(Rs {p['amount']:,.0f}) is above our automatic approval limit, so a support supervisor is "
                "reviewing it now. You'll get an update in this chat once it is decided."
            )
        else:
            status, reply = v.get("status", "resolved"), v.get("reply", "")
        latency = time.perf_counter() - started
        if note is None:
            M.TICKETS.labels(v.get("intent") or "unknown", status).inc()
            M.TICKET_LATENCY.observe(latency)
        return {
            "thread_id": thread_id,
            "turn": v.get("turn", 0),
            "status": status,
            "reply": reply,
            "intent": v.get("intent"),
            "order_id": v.get("order_id"),
            "agents_used": v.get("agents_used", []),
            "approval": pending[0] if pending else None,
            "offer": v.get("offer"),
            "redacted": v.get("redactions", {}),
            "threats": v.get("threats", []),
            "verification": v.get("verification", {}),
            "llm_calls": len(calls),
            "facts_used": sorted(v.get("facts") or {}),
            "latency_ms": int(latency * 1000),
        }

    # ------------------------------------------------------------------ human-in-the-loop
    def pending_approvals(self) -> list[dict]:
        return self.store.pending_refunds()

    def decide(self, refund_id: str, approved: bool, reviewer: str = "supervisor") -> dict:
        refund = self.store.get_refund(refund_id)
        if not refund or refund["status"] != "pending_approval" or not refund.get("thread_id"):
            raise LookupError(f"No pending refund '{refund_id}'")
        calls = start_budget()
        started = time.perf_counter()
        self.graph.invoke(Command(resume={"approved": approved, "reviewer": reviewer}), self._config(refund["thread_id"]))
        return self._response(refund["thread_id"], started, calls)

    # ------------------------------------------------------------------ inspection
    def history(self, thread_id: str) -> list[dict]:
        msgs = self._snapshot(thread_id).get("messages", [])
        return [{"role": "customer" if m.type == "human" else "assistant", "content": m.content} for m in msgs]

    def traces(self, thread_id: str) -> list[dict]:
        return self.tracer.for_thread(thread_id)
