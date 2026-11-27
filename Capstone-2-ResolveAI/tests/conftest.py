"""Test doubles: a deterministic tool-calling fake LLM, a hashing embedder and a fake retention crew.
Tests run in seconds, offline, with no model downloads."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

from resolveai.config import Settings
from resolveai.llm import LLMRouter
from resolveai.ml.models import MODEL_FILE, train
from resolveai.observability.tracing import TraceStore
from resolveai.rag.retriever import PolicyRetriever
from resolveai.service import ResolveService
from resolveai.store.db import Store
from resolveai.store.seed import seed_database

ROOT = Path(__file__).resolve().parents[1]
ORDER_RE = re.compile(r"ORD-\d{5}")


class FakeEmbedder:
    dim = 256

    def _vec(self, text):
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = np.linalg.norm(v)
        return (v / n if n else v).tolist()

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeLLM(BaseChatModel):
    """Behaves like a small instruction-following model, keyed on the ROLE line of each prompt.
    mode: "ok" | "fail" (raises) | "overpromise" (compose claims an approved refund)"""

    mode: str = "ok"
    calls: list = []
    triage_override: ClassVar[str | None] = None  # simulate an LLM that disagrees with the rules
    tools_bound: list = []

    @property
    def _llm_type(self) -> str:
        return "fake"

    def bind_tools(self, tools, **kwargs):
        return self.model_copy(update={"tools_bound": [getattr(t, "name", str(t)) for t in tools]})

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        FakeLLM.calls.append(messages)
        if self.mode == "fail":
            raise ConnectionError("model backend down")
        system = messages[0].content if messages else ""
        last = messages[-1]
        if self.tools_bound:  # ReAct order agent
            if isinstance(last, ToolMessage):
                msg = AIMessage(f"Here is the update: {str(last.content)[:200]}")
            else:
                text = " ".join(m.content for m in messages if isinstance(m, HumanMessage))
                oid = ORDER_RE.search(text)
                call = (
                    {"name": "lookup_order", "args": {"order_id": oid.group(0)}, "id": "call_1"}
                    if oid
                    else {"name": "list_my_orders", "args": {}, "id": "call_1"}
                )
                msg = AIMessage("", tool_calls=[call])
        elif system.startswith("ROLE: triage"):
            from resolveai.agents.graph import rule_triage

            latest = last.content.split("LATEST MESSAGE:")[-1]
            r = rule_triage(latest)
            oid = ORDER_RE.search(latest)
            msg = AIMessage(
                json.dumps(
                    {
                        "intent": FakeLLM.triage_override or r["intent"],
                        "order_id": oid.group(0) if oid else None,
                        "refund_reason": r["refund_reason"],
                    }
                )
            )
        elif system.startswith("ROLE: rewrite"):
            msg = AIMessage(last.content)
        elif system.startswith("ROLE: grade"):
            msg = AIMessage("yes")
        elif system.startswith("ROLE: compose"):
            facts = json.loads(last.content.split("FACTS:\n", 1)[1].split("\n\nCUSTOMER MESSAGE:")[0])
            msg = AIMessage(_compose(facts, self.mode))
        else:
            msg = AIMessage("ok")
        return ChatResult(generations=[ChatGeneration(message=msg)])


def _compose(facts: dict, mode: str) -> str:
    name = facts.get("profile", {}).get("first_name", "there")
    parts = [f"Hi {name},"]
    if mode == "overpromise":
        parts.append("great news, your refund has been approved and processed!")
    if mode == "deny":
        return f"Hi {name}, unfortunately we cannot process a cancellation or refund for this order."
    if mode == "terse":
        return f"Hi {name}, thanks for reaching out - we are on it."

    if r := facts.get("refund"):
        parts.append(f"refund {r['refund_id']} for {r['order_id']} is {r['status']}.")
    if d := facts.get("refund_decision"):
        parts.append(d.get("explanation") or d.get("message", ""))
    if (o := facts.get("order")) and "order_id" in o:
        parts.append(f"order {o['order_id']} is {o['status']}.")
    elif o and o.get("error"):
        parts.append(o["message"])
    if facts.get("coupon"):
        parts.append(f"You get a Rs {facts['coupon']:.0f} coupon.")
    if offer := facts.get("retention_offer"):
        parts.append(f"Here is {offer['discount_pct']}% discount on your next order.")
    if facts.get("policy_hits"):
        parts.append(f"Per our {facts['policy_hits'][0]['policy']}: {facts['policy_hits'][0]['text'][:120]}")
    if facts.get("need_order_id"):
        parts.append("Please share your order ID.")
    return " ".join(parts)


class FakeCrew:
    def __init__(self, discount_pct=50):
        self.discount_pct = discount_pct  # deliberately above every cap: tests the clamp
        self.calls = 0

    def propose(self, profile, case):
        self.calls += 1
        return {"discount_pct": self.discount_pct, "message": "We value you!", "rationale": "test"}


@pytest.fixture(scope="session")
def models_dir(tmp_path_factory):
    """Models for the agent tests. Uses your train() when it is implemented; until then (story RES-101) a
    pre-trained reference model is used, so Sprint 2-3 tests are never blocked by one unfinished story.
    Your train() itself is graded by tests/test_data_and_models.py."""
    d = tmp_path_factory.mktemp("models")
    try:
        train(d)
    except NotImplementedError:
        shutil.copy(ROOT / "tests" / "fixtures" / MODEL_FILE, d / MODEL_FILE)
    return d


@pytest.fixture
def settings(tmp_path, models_dir) -> Settings:
    return Settings(
        db_path=tmp_path / "db.sqlite",
        checkpoint_db=tmp_path / "cp.sqlite",
        chroma_dir=tmp_path / "chroma",
        trace_db=tmp_path / "traces.sqlite",
        models_dir=models_dir,
        policies_dir=ROOT / "knowledge" / "policies",
    )


@pytest.fixture
def store(settings) -> Store:
    st = Store(settings.db_path)
    seed_database(st, settings.today)
    return st


@pytest.fixture
def retriever(settings) -> PolicyRetriever:
    r = PolicyRetriever(settings.chroma_dir, settings.policies_dir, FakeEmbedder())
    r.index_policies()
    return r


def make_service(settings, store, retriever, mode="ok", crew=None) -> ResolveService:
    FakeLLM.calls = []
    llm = FakeLLM(mode=mode)
    return ResolveService(
        settings,
        store=store,
        router=LLMRouter(llm, llm, max_calls_per_ticket=12),
        retriever=retriever,
        crew=crew or FakeCrew(),
        tracer=TraceStore(settings.trace_db),
        checkpointer=InMemorySaver(),
    )


@pytest.fixture
def service(settings, store, retriever) -> ResolveService:
    return make_service(settings, store, retriever)
