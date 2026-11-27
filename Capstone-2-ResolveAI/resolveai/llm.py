"""LLM access for every agent: free providers, a small/strong router with fallback, and a
per-ticket call budget so a misbehaving agent can never loop (or spend) without limit.
"""

from __future__ import annotations

import contextvars
import time

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage

from resolveai.observability import agent_counters as M


class BudgetExceeded(RuntimeError):
    pass


class LLMUnavailable(RuntimeError):
    pass


# Calls made while handling the current ticket (set per request by the service layer).
_calls: contextvars.ContextVar[list | None] = contextvars.ContextVar("llm_calls", default=None)


def start_budget() -> list:
    calls: list = []
    _calls.set(calls)
    return calls


def build_chat_model(provider: str, model: str, settings) -> BaseChatModel:
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model,
            base_url=settings.ollama_url,
            temperature=settings.temperature,
            client_kwargs={"timeout": settings.llm_timeout_s},
        )
    if provider == "groq":
        if not settings.groq_api_key:
            raise LLMUnavailable("RESOLVE_GROQ_API_KEY is empty - create a free key at console.groq.com")
        from langchain_groq import ChatGroq

        return ChatGroq(model=model, api_key=settings.groq_api_key, temperature=settings.temperature, timeout=60)
    raise LLMUnavailable(f"Unknown provider '{provider}' (use 'ollama' or 'groq')")


class LLMRouter:
    """small: triage / rewriting / grading / composing.  strong: tool-calling agents.
    If the chosen tier fails, the other tier is tried before giving up."""

    def __init__(self, small: BaseChatModel, strong: BaseChatModel, max_calls_per_ticket: int = 10):
        self.models = {"small": small, "strong": strong}
        self.max_calls = max_calls_per_ticket

    @classmethod
    def from_settings(cls, s) -> LLMRouter:
        return cls(
            build_chat_model(s.small_provider, s.small_model, s),
            build_chat_model(s.strong_provider, s.strong_model, s),
            s.max_agent_steps,
        )

    def model(self, tier: str) -> BaseChatModel:
        return self.models[tier]

    def record(self, tier: str, purpose: str) -> None:
        """[RES-106] TODO - Per-ticket cost guard: append {"tier", "purpose"} to the current budget list
        (_calls.get()); if it already holds self.max_calls entries, count M.GUARDRAIL("llm_budget_exceeded")
        and raise BudgetExceeded.
        Always count M.LLM_CALLS.
        """
        calls = _calls.get()
        if calls is not None:
            if len(calls) >= self.max_calls:
                M.GUARDRAIL.labels("llm_budget_exceeded").inc()
                raise BudgetExceeded(f"Per-ticket LLM call limit ({self.max_calls}) exceeded")
            calls.append({"tier": tier, "purpose": purpose})
        M.LLM_CALLS.labels(tier, purpose).inc()

    def invoke(self, tier: str, messages: list[BaseMessage], purpose: str) -> AIMessage:
        """[RES-106] TODO - Call the chosen tier; on any provider error try the other tier; re-raise BudgetExceeded;
        if both fail raise LLMUnavailable. Call self.record before each attempt and observe M.LLM_LATENCY.
        """
        if tier not in self.models:
            raise ValueError(f"Unknown LLM tier '{tier}'")

        fallback_tier = "strong" if tier == "small" else "small"
        failures = []
        for attempt_tier in (tier, fallback_tier):
            self.record(attempt_tier, purpose)
            started = time.perf_counter()
            try:
                return self.model(attempt_tier).invoke(messages)
            except BudgetExceeded:
                raise
            except Exception as exc:
                failures.append((attempt_tier, exc))
            finally:
                M.LLM_LATENCY.labels(attempt_tier).observe(time.perf_counter() - started)

        details = "; ".join(f"{attempt_tier}: {error}" for attempt_tier, error in failures)
        raise LLMUnavailable(f"All LLM tiers failed ({details})") from failures[-1][1]
