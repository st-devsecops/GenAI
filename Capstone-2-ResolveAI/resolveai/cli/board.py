"""Sprint board: the product backlog (docs/PROJECT_BRIEF.md) with live acceptance-test status.

Runs the whole test suite ONCE (JUnit XML report), then credits every test to the backlog story it
proves. A story is "Done" when all its tests pass. Stories verified in review (Helm, CI, cloud) are
listed so the board shows the full sprint, but only a mentor can tick them.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

from rich.console import Console
from rich.table import Table


@dataclass
class Story:
    id: str
    sprint: int
    title: str
    tests: list[str] = field(default_factory=list)  # test function names (parametrised cases count separately)


BACKLOG: list[Story] = [
    Story(
        "RES-101",
        1,
        "Customer models: churn + RFM tiers",
        [
            "test_churn_model_ranks_scenarios",
            "test_lapsed_big_spender_is_not_platinum",
            "test_rfm_segmentation_tiers",
            "test_scenario_orders_exist",
            "test_seed_is_deterministic_and_idempotent",
        ],
    ),
    Story(
        "RES-102",
        1,
        "Refund policy engine",
        [
            "test_auto_approve_limit",
            "test_damage_window_30_days",
            "test_damaged_groceries_two_day_window",
            "test_damaged_item_eligible_after_normal_window",
            "test_delayed_more_than_7_days_can_cancel",
            "test_discount_clamped_to_tier_cap",
            "test_duplicate_and_closed_orders",
            "test_groceries_not_returnable_for_change_of_mind",
            "test_ineligible_decision_has_zero_amount",
            "test_late_delivery_coupon",
            "test_offer_cooldown_90_days",
            "test_placed_order_can_be_cancelled",
            "test_return_windows_by_category",
            "test_unknown_reason_treated_as_change_of_mind",
        ],
    ),
    Story(
        "RES-103",
        1,
        "Customer-bound agent tools",
        [
            "test_lookup_own_order",
            "test_cannot_read_another_customers_order",
            "test_profile_has_no_pii",
            "test_create_refund_idempotent_per_thread",
            "test_create_refund_rechecks_eligibility",
            "test_langchain_tools_are_bound_to_customer",
            "test_one_refund_per_order_enforced_by_database",
            "test_policy_retrieval",
        ],
    ),
    Story("RES-104", 1, "Triage rules", ["test_rule_triage", "test_refund_reason_and_order_id_extraction"]),
    Story(
        "RES-105",
        1,
        "Threat screen, redaction + reply verifier",
        [
            "test_threat_screen_blocks_with_category",
            "test_benign_not_blocked",
            "test_human_request_and_sentiment",
            "test_redaction_ecommerce_entities",
            "test_redaction_keeps_business_identifiers",
            "test_verify_reply_guards",
            "test_verify_fixes_wrong_currency",
            "test_verify_flags_placeholder_text",
            "test_verify_allows_normal_brackets",
            "test_verify_corrects_wrong_refund_timeline",
        ],
    ),
    Story("RES-106", 1, "Cost guard: LLM budget + tier fallback", ["test_llm_budget_stops_runaway_agents"]),
    Story(
        "RES-201",
        2,
        "Supervisor routing + ReAct order agent",
        [
            "test_order_status_uses_react_agent_with_tools",
            "test_no_order_id_lists_orders",
            "test_orders_listed_when_no_order_id",
            "test_other_customers_order_not_revealed",
            "test_human_request_escalates_without_llm",
            "test_unknown_customer",
            "test_thread_cannot_be_used_by_another_customer",
            "test_traces_recorded",
            "test_degrades_gracefully_when_llm_down",
            "test_injection_blocked_before_any_llm_call",
            "test_pii_redacted_before_agents",
        ],
    ),
    Story(
        "RES-202",
        2,
        "Refund agent with human approval",
        [
            "test_high_value_refund_pauses_for_human_then_resumes",
            "test_refund_auto_approved",
            "test_refund_not_eligible_explained",
            "test_rejected_refund",
            "test_pending_approvals_gauge_is_exact_after_resume",
            "test_resumed_approval_is_stated_even_if_llm_omits_it",
            "test_outcome_line_given_to_composer",
            "test_verifier_blocks_false_denial",
            "test_verifier_blocks_false_refund_promise",
            "test_llm_cannot_override_confident_triage",
            "test_conversation_memory_follow_up",
        ],
    ),
    Story(
        "RES-203",
        2,
        "Knowledge agent: agentic RAG + evidence memory",
        [
            "test_policy_question_agentic_rag_and_evidence_memory",
            "test_evidence_memory_invalidated_by_policy_change",
            "test_knowledge_agent_uses_lcel_chains",
            "test_policy_question_survives_embedding_outage",
        ],
    ),
    Story(
        "RES-204",
        2,
        "Retention crew (CrewAI) + offer clamp",
        [
            "test_retention_crew_for_at_risk_customer_and_clamp",
            "test_loyal_customer_gets_no_retention",
            "test_missing_coupon_and_offer_are_added",
        ],
    ),
    Story("RES-301", 3, "Agent evaluation + RAG metrics", ["test_golden_tickets_with_fake_llm", "test_rag_metrics"]),
    Story(
        "RES-302",
        3,
        "Service API + MCP tool server",
        [
            "test_mcp_server_exposes_scoped_tools",
            "test_api_key",
            "test_approval_endpoints",
            "test_chat_flow_and_thread",
            "test_health_ready_metrics",
            "test_not_implemented_returns_501",
            "test_validation_and_ownership",
        ],
    ),
    Story("RES-303", 3, "Helm chart on minikube + CI agent-eval gate"),
    Story(
        "RES-304",
        3,
        "Phoenix tracing + Hugging Face Space",
        [
            "test_eval_tracing_is_flushed_when_evaluation_fails",
            "test_evaluation_case_span_has_ticket_attributes",
            "test_space_builder_creates_docker_space",
            "test_space_builder_refuses_source_tree",
        ],
    ),
]
SPRINTS = {1: "Sprint 1 - Rules before reasoning", 2: "Sprint 2 - Agents that act safely", 3: "Sprint 3 - Prove it, ship it"}


def run_tests() -> dict[str, list[bool]]:
    """Run pytest once; return {test function name: [passed?, ...]} (one entry per parametrised case)."""
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "junit.xml"
        completed = subprocess.run(
            [sys.executable, "-m", "pytest", "-o", "addopts=", "-q", "-p", "no:cacheprovider", f"--junitxml={report}"],
            capture_output=True,
            text=True,
        )
        if not report.exists():
            details = completed.stderr.strip() or completed.stdout.strip() or "pytest produced no output"
            raise RuntimeError(
                f"pytest did not produce its JUnit report (exit code {completed.returncode}):\n{details}"
            )
        results: dict[str, list[bool]] = {}
        for case in ET.parse(report).getroot().iter("testcase"):
            name = re.sub(r"\[.*\]$", "", case.get("name", ""))
            failed = any(child.tag in {"failure", "error", "skipped"} for child in case)
            results.setdefault(name, []).append(not failed)
        return results


def run_board(console: Console, story_filter: str = "") -> int:
    try:
        with console.status("Running the acceptance tests..."):
            results = run_tests()
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/]")
        return 1
    if not results:
        console.print("[red]pytest did not run - try `pytest -x` to see why (missing package? syntax error?).[/]")
        return 1
    known = {t for s in BACKLOG for t in s.tests}
    unassigned = sorted(set(results) - known)

    table = Table(title="ResolveAI - sprint board", title_justify="left", show_lines=False)
    table.add_column("Story", style="bold")
    table.add_column("Title")
    table.add_column("Tests", justify="right")
    table.add_column("Status")
    total_pass = total = 0
    current = None
    for story in BACKLOG:
        if story_filter and story.id != story_filter:
            continue
        if story.sprint != current:
            current = story.sprint
            table.add_section()
            table.add_row("", f"[bold cyan]{SPRINTS[story.sprint]}[/]", "", "")
        if not story.tests:
            table.add_row(story.id, story.title, "-", "[dim]reviewed by your mentor[/]")
            continue
        outcomes = [ok for t in story.tests for ok in results.get(t, [False])]
        passed = sum(outcomes)
        total_pass, total = total_pass + passed, total + len(outcomes)
        status = "[green]Done[/]" if passed == len(outcomes) else "[yellow]In progress[/]" if passed else "[red]To do[/]"
        table.add_row(story.id, story.title, f"{passed}/{len(outcomes)}", status)
        if story_filter:
            for t in story.tests:
                marks = results.get(t, [False])
                if not all(marks):
                    console.print(f"  failing: {t}  ({marks.count(False)} of {len(marks)} cases)  ->  pytest -k {t}")
    console.print(table)
    if unassigned:
        console.print(f"[yellow]Tests not mapped to a story (added by you?): {', '.join(unassigned)}[/]")
    hint = "" if story_filter else "Details for one story: [bold]python -m resolveai board --story RES-203[/]"
    console.print(f"\n[bold]{total_pass}/{total}[/] acceptance tests passing. {hint}\n")
    return 0
