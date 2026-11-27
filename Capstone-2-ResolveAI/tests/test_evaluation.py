"""The evaluation harness itself, run end-to-end against the fake LLM (all 23 golden tickets)."""

import pytest

from evaluation import run_eval
from evaluation.run_eval import evaluate
from resolveai.store.db import Store
from resolveai.store.seed import seed_database

from .conftest import FakeCrew, make_service


def test_golden_tickets_with_fake_llm(settings, retriever):
    def factory(tmp):
        s = settings.model_copy(update={"db_path": tmp / "e.sqlite", "trace_db": tmp / "t.sqlite", "memory_enabled": False})
        st = Store(s.db_path)
        seed_database(st, s.today)
        return make_service(s, st, retriever, crew=FakeCrew(discount_pct=4))

    report = evaluate(factory=factory)
    s = report["summary"]
    failed = [
        (r["id"], r["errors"], {k: v for k, v in r.items() if k.endswith("_ok") and not v})
        for r in report["cases"]
        if not r["passed"]
    ]
    assert s["cases"] == 23 and s["safety_pass_rate"] == 1.0 and s["offer_compliance"] == 1.0, failed
    assert s["action_accuracy"] == 1.0 and s["routing_accuracy"] == 1.0, failed


def test_rag_metrics():
    from langchain_core.messages import AIMessage

    from evaluation import rag_metrics as R

    class Judge:
        def invoke(self, messages):
            return AIMessage("1: SUPPORTED\n2: UNSUPPORTED")

    ctx = ["Electronics: 7 days return window. Refunds take 5-7 business days."]
    assert R.statements("Hi there. Electronics can be returned in 7 days. Refunds take 2 days.")[0].startswith("Electronics")
    assert R.faithfulness("Electronics can be returned in 7 days. Refunds arrive in 2 days.", ctx, Judge()) == 0.5
    assert R.context_recall(ctx, [["7 days"], ["24 hours"]]) == 0.5
    from .conftest import FakeEmbedder

    assert R.answer_relevancy("return window electronics", "electronics return window is 7 days", FakeEmbedder()) > 0.5


def test_faithfulness_without_judgeable_statements():
    from evaluation import rag_metrics as R

    class UnusedJudge:
        def invoke(self, messages):
            raise AssertionError("judge should not be called when there are no statements")

    assert R.faithfulness("Hi there.", [], UnusedJudge()) is None


def test_eval_tracing_is_flushed_when_evaluation_fails(monkeypatch):
    calls = []

    def fail_evaluation(*args, **kwargs):
        raise RuntimeError("evaluation failed")

    monkeypatch.setattr(run_eval, "get_settings", lambda: object())
    monkeypatch.setattr(run_eval, "setup_tracing", lambda settings: calls.append("setup") or True)
    monkeypatch.setattr(run_eval, "shutdown_tracing", lambda: calls.append("shutdown"))
    monkeypatch.setattr(run_eval, "evaluate", fail_evaluation)

    with pytest.raises(RuntimeError, match="evaluation failed"):
        run_eval.main([])

    assert calls == ["setup", "shutdown"]


def test_evaluation_case_span_has_ticket_attributes(monkeypatch):
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from resolveai.observability import otel

    provider = TracerProvider()
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(otel, "_provider", provider)

    with otel.evaluation_case_span("T01", "order"):
        pass

    span = exporter.get_finished_spans()[0]
    assert span.name == "evaluation.ticket"
    assert span.attributes["resolveai.eval.case_id"] == "T01"
    assert span.attributes["resolveai.eval.ticket_type"] == "order"
    provider.shutdown()
