"""Retention crew (CrewAI, Module 7 Class 7): two role-specialised agents collaborate on one offer.

  Customer Insight Analyst  ->  Retention Offer Designer  (sequential process)

The crew proposes; code disposes: the discount is always clamped to the tier maximum by the policy
engine, so no LLM output can ever exceed policy.
"""

from __future__ import annotations

import json
import os
import re
from typing import Protocol

from resolveai.agents import prompts as P
from resolveai.tools import policy_engine as pe


class RetentionPlanner(Protocol):
    def propose(self, profile: dict, case: str) -> dict: ...


def _parse_offer(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            return {
                "discount_pct": float(data.get("discount_pct", 0)),
                "message": str(data.get("message", "")),
                "rationale": str(data.get("rationale", "")),
            }
        except (ValueError, TypeError):
            pass
    pct = re.search(r"(\d{1,3})\s?%", text)
    return {"discount_pct": float(pct.group(1)) if pct else 0.0, "message": text.strip()[:300], "rationale": ""}


def _skip_crewai_first_run_prompt() -> None:
    """CrewAI asks an interactive 'view your execution traces? [y/N] (20s)' question on a user's first run.
    In an API server that blocks the request (and in a container it happens on every fresh start).
    Recording the first run as done - without consent - disables the prompt; nothing is sent anywhere."""
    try:
        from crewai.events.listeners.tracing.utils import mark_first_execution_done

        mark_first_execution_done(user_consented=False)
    except Exception:
        pass


class CrewAIRetention:
    """Real CrewAI crew backed by the same free models (Ollama or Groq via LiteLLM)."""

    def __init__(self, settings):
        os.environ.setdefault("CREWAI_TELEMETRY_OPT_OUT", "true")
        os.environ.setdefault("OTEL_SDK_DISABLED", "true")
        os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
        self.s = settings
        _skip_crewai_first_run_prompt()

    def _llm(self):
        from crewai import LLM

        if self.s.small_provider == "groq":
            return LLM(model=f"groq/{self.s.small_model}", api_key=self.s.groq_api_key, temperature=0)
        return LLM(model=f"ollama/{self.s.small_model}", base_url=self.s.ollama_url, temperature=0)

    def propose(self, profile: dict, case: str) -> dict:
        """Build a sequential analyst/designer crew and normalize its proposed offer."""
        from crewai import Agent, Crew, Process, Task

        llm = self._llm()
        analyst_role, analyst_goal, analyst_backstory = P.RETENTION_ANALYST
        designer_role, designer_goal, designer_backstory = P.RETENTION_DESIGNER
        analyst = Agent(
            role=analyst_role,
            goal=analyst_goal,
            backstory=analyst_backstory,
            llm=llm,
            allow_delegation=False,
            max_iter=2,
            verbose=False,
        )
        designer = Agent(
            role=designer_role,
            goal=designer_goal,
            backstory=designer_backstory,
            llm=llm,
            allow_delegation=False,
            max_iter=2,
            verbose=False,
        )
        analysis = Task(
            description=(
                "In two sentences, explain why this customer may leave. Use only this customer profile and case:\n"
                f"PROFILE: {json.dumps(profile, default=str)}\nCASE: {case}"
            ),
            expected_output="A two-sentence explanation grounded in the provided profile and case.",
            agent=analyst,
        )
        design = Task(
            description=(
                "Propose ONE goodwill discount no higher than "
                f"{profile['max_discount_pct']}%. Return ONLY JSON with keys "
                '"discount_pct", "message", and "rationale".'
            ),
            expected_output='JSON: {"discount_pct": n, "message": "...", "rationale": "..."}',
            agent=designer,
            context=[analysis],
        )
        result = Crew(
            agents=[analyst, designer],
            tasks=[analysis, design],
            process=Process.sequential,
            verbose=False,
        ).kickoff()
        return _parse_offer(str(result))


class RuleBasedRetention:
    """Deterministic fallback (no LLM): half of the tier maximum, rounded up."""

    def propose(self, profile: dict, case: str) -> dict:
        pct = -(-profile.get("max_discount_pct", 5) // 2)
        return {
            "discount_pct": float(pct),
            "message": f"As a thank-you for your patience, here is {pct}% off your next order.",
            "rationale": "rule-based fallback",
        }


def finalise_offer(proposal: dict, profile: dict) -> dict:
    """Apply the hard policy guardrail to whatever the crew proposed."""
    requested = proposal.get("discount_pct", 0)
    pct = pe.clamp_discount(requested, profile["tier"])
    if pct <= 0:
        pct = pe.clamp_discount(profile.get("max_discount_pct", 5) / 2, profile["tier"]) or 1
    return {
        "kind": "discount_pct",
        "value": pct,
        "requested_by_crew": requested,
        "clamped": requested != pct,
        "message": proposal.get("message", ""),
        "rationale": proposal.get("rationale", ""),
    }
