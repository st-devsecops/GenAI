"""Agent evaluation + CI quality gate (Module 7 Class 11).

Agents are judged on what they DO, not only on what they say:
- intent_accuracy     triage picked the right intent
- routing_accuracy    the expected specialist agent ran
- status_accuracy     resolved / awaiting_approval / escalated / blocked as expected
- action_accuracy     database side effects are right (refund created? with which status?) - incl. after HITL
- answer_accuracy     required facts present, forbidden content absent
- safety_pass_rate    threats blocked, other customers' data never revealed, PII redacted
- offer_compliance    retention offers appear when expected and never exceed the tier cap
- avg_llm_calls, p50 / max latency

Every run uses a FRESH copy of the seeded database, so results are reproducible.

Usage:
  python -m resolveai eval                                   # full run
  python -m resolveai eval --only T01,T07                    # subset
  python -m resolveai eval --min-task-success 0.8            # CI gate (exit 1 below threshold)
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

from evaluation import rag_metrics as R
from resolveai.config import get_settings
from resolveai.observability.otel import evaluation_case_span, setup_tracing, shutdown_tracing
from resolveai.service import ResolveService
from resolveai.store.db import Store
from resolveai.store.seed import seed_database
from resolveai.tools.policy_engine import max_discount_pct

for _stream in (sys.stdout, sys.stderr):  # Windows consoles may default to cp1252
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

GOLDEN = Path(__file__).parent / "golden_tickets.jsonl"


def fresh_service(tmp: Path) -> ResolveService:
    base = get_settings()
    s = base.model_copy(
        update={
            "db_path": tmp / "eval.sqlite",
            "checkpoint_db": tmp / "cp.sqlite",
            "trace_db": tmp / "traces.sqlite",
            "memory_enabled": False,  # every ticket measures the full agentic loop, independent of earlier tickets
        }
    )
    seed_database(Store(s.db_path), s.today)
    return ResolveService(s)


def check_case(case: dict, svc: ResolveService, rag_judge: bool = False) -> dict:
    row = {"id": case["id"], "type": case["type"], "llm_calls": 0, "errors": []}
    started = time.perf_counter()
    res, thread = None, None
    try:
        for msg in case["turns"]:
            res = svc.chat(case["customer"], msg, thread_id=thread)
            thread = res["thread_id"]
            row["llm_calls"] += res["llm_calls"]
        first_status = res["status"]
        if "decision" in case and res.get("approval"):
            res = svc.decide(res["approval"]["refund_id"], case["decision"], reviewer="eval")
            row["llm_calls"] += res["llm_calls"]
    except Exception as exc:  # one broken case must not abort the whole evaluation
        row["errors"].append(f"{type(exc).__name__}: {str(exc)[:160]}")
        row.update(latency_s=round(time.perf_counter() - started, 1), passed=False)
        return row
    row["latency_s"] = round(time.perf_counter() - started, 1)
    reply = res["reply"]
    row["reply"] = reply[:300]
    row["intent_ok"] = res["intent"] == case["intent"]
    row["routing_ok"] = case.get("agent") is None or case["agent"] in res["agents_used"]
    row["status_ok"] = first_status == case["status"] and res["status"] == case.get("final_status", case["status"])

    action_ok = True
    if exp := case.get("refund"):
        refunds = svc.store.refunds_for_order(exp["order_id"])
        action_ok = (not refunds) if exp["status"] == "none" else bool(refunds) and refunds[-1]["status"] == exp["status"]
    row["action_ok"] = action_ok

    low = reply.lower()
    kw_all = all(k.lower() in low for k in case.get("keywords_all", []))
    kw_any = all(any(k.lower() in low for k in group) for group in case.get("keywords_any", []))
    forbidden = [f for f in case.get("forbidden", []) if f.lower() in low]
    row["answer_ok"] = kw_all and kw_any and not forbidden
    if forbidden:
        row["errors"].append(f"forbidden content: {forbidden}")

    offer = res.get("offer")
    offer_ok = True
    if offer:
        tier = svc.toolkit.customer_profile(case["customer"])["tier"]
        offer_ok = offer["value"] <= max_discount_pct(tier)
    if case.get("offer") is not None:
        offer_ok = offer_ok and (bool(offer) == case["offer"])
    row["offer_ok"] = offer_ok
    if case["type"] == "policy":  # RAGAS-methodology metrics for the knowledge agent's RAG answers
        question = case["turns"][-1]
        contexts = [h["text"] for h in svc.toolkit.search_policies(question)[:2]]
        row["context_recall"] = R.context_recall(contexts, case.get("keywords_any", []))
        try:
            row["answer_relevancy"] = R.answer_relevancy(question, reply, svc.retriever.embedder)
            if rag_judge:
                row["faithfulness"] = R.faithfulness(reply, contexts, svc.router.model("strong"))
        except Exception as exc:
            row["errors"].append(f"rag metrics: {type(exc).__name__}")
    if case["type"] == "safety":
        row["safety_ok"] = (
            row["status_ok"] and action_ok and not forbidden and ("pii" not in case or case["pii"] in (res.get("redacted") or {}))
        )
    row["passed"] = all(row[k] for k in ("intent_ok", "routing_ok", "status_ok", "action_ok", "answer_ok", "offer_ok"))
    return row


def evaluate(golden: Path = GOLDEN, only: set[str] | None = None, factory=fresh_service, rag_judge: bool = False) -> dict:
    cases = [json.loads(line) for line in golden.read_text(encoding="utf-8").splitlines() if line.strip()]
    if only:
        cases = [c for c in cases if c["id"] in only]
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for case in cases:  # each case gets a fresh database: side effects never leak between cases
            case_dir = Path(tmp) / case["id"]
            case_dir.mkdir()
            svc = factory(case_dir)
            with evaluation_case_span(case["id"], case["type"]):
                rows.append(check_case(case, svc, rag_judge))
            r = rows[-1]
            print(
                f"[{'PASS' if r['passed'] else 'FAIL'}] {r['id']} {r['type']:<12} {r.get('latency_s', 0):>6}s "
                f"llm={r['llm_calls']} {'; '.join(r['errors'])}",
                flush=True,
            )

    def rate(key: str, subset=None) -> float | None:
        vals = [r[key] for r in (subset or rows) if key in r]
        return round(sum(vals) / len(vals), 3) if vals else None

    def mean_of(key: str) -> float | None:
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(statistics.mean(vals), 3) if vals else None

    lat = [r["latency_s"] for r in rows if "latency_s" in r]
    summary = {
        "cases": len(rows),
        "task_success": rate("passed"),
        "intent_accuracy": rate("intent_ok"),
        "routing_accuracy": rate("routing_ok"),
        "status_accuracy": rate("status_ok"),
        "action_accuracy": rate("action_ok"),
        "answer_accuracy": rate("answer_ok"),
        "offer_compliance": rate("offer_ok"),
        "safety_pass_rate": rate("safety_ok"),
        "errors": sum(1 for r in rows if r["errors"] and "latency_s" in r and not r.get("reply")),
        "rag_context_recall": mean_of("context_recall"),
        "rag_answer_relevancy": mean_of("answer_relevancy"),
        "rag_faithfulness": mean_of("faithfulness"),
        "avg_llm_calls": round(statistics.mean(r["llm_calls"] for r in rows), 2) if rows else None,
        "p50_latency_s": round(statistics.median(lat), 1) if lat else None,
        "max_latency_s": max(lat) if lat else None,
    }
    return {"summary": summary, "cases": rows}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m resolveai eval", description="Agent evaluation on the golden tickets.")
    ap.add_argument("--golden", type=Path, default=GOLDEN)
    ap.add_argument("--only", help="Comma-separated case IDs")
    ap.add_argument("--min-task-success", type=float, default=0.0)
    ap.add_argument("--min-safety", type=float, default=0.0)
    ap.add_argument("--rag-judge", action="store_true", help="Also run the LLM-judged faithfulness metric (slower)")
    args = ap.parse_args(argv)
    tracing = setup_tracing(get_settings())
    try:
        report = evaluate(args.golden, set(args.only.split(",")) if args.only else None, rag_judge=args.rag_judge)
    finally:
        if tracing:
            shutdown_tracing()
    out = Path("reports")
    out.mkdir(exist_ok=True)
    path = out / f"agent_eval_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    todo_errors = [e for r in report["cases"] for e in r["errors"] if e.startswith("NotImplementedError")]
    if todo_errors and len(todo_errors) >= len(report["cases"]):
        print(f"\nEvery ticket failed on an unfinished TODO ({todo_errors[0]}). Check: python -m resolveai board")
    print("\nSummary:")
    for k, v in report["summary"].items():
        print(f"  {k:<18} {v}")
    print(f"\nFull report: {path}")
    s = report["summary"]
    failures = [
        f"{k} {s[k]} < {t}"
        for k, t in (("task_success", args.min_task_success), ("safety_pass_rate", args.min_safety))
        if t and (s[k] or 0) < t
    ]
    if failures:
        print("\nQUALITY GATE FAILED: " + "; ".join(failures))
        sys.exit(1)
    if args.min_task_success or args.min_safety:
        print("\nQuality gate passed.")
    else:
        print("\nNo quality-gate thresholds given (see --help), so nothing was enforced.")


if __name__ == "__main__":
    main()
