"""OpenTelemetry tracing to Arize Phoenix (free, open-source LLM observability).

When RESOLVE_PHOENIX_ENDPOINT is set, every LangGraph node, LLM call, tool call and retriever call is
exported as an OpenTelemetry span (OpenInference conventions): prompts, token counts, latencies and
errors appear as one tree per ticket in the Phoenix UI (http://localhost:6006).

Start Phoenix with Docker:  docker run -p 6006:6006 arizephoenix/phoenix:<tag>   (or `docker compose up`)
Leave the endpoint empty to disable tracing (tests, CI).
"""

from __future__ import annotations

import logging

log = logging.getLogger("resolveai.otel")
_provider = None


def setup_tracing(settings) -> bool:
    """Instrument LangChain/LangGraph once per process. Returns True when spans are being exported."""
    global _provider
    if _provider is not None:
        return True
    if not settings.phoenix_endpoint:
        return False
    try:
        from openinference.instrumentation.langchain import LangChainInstrumentor
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError as exc:  # tracing is optional - never stop the service for it
        log.warning("Tracing disabled, missing package: %s", exc)
        return False
    # Phoenix groups traces by the openinference project name resource attribute.
    provider = TracerProvider(resource=Resource.create({"openinference.project.name": settings.phoenix_project}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.phoenix_endpoint)))
    LangChainInstrumentor().instrument(tracer_provider=provider)
    _provider = provider
    log.info("Tracing to Phoenix at %s (project %s)", settings.phoenix_endpoint, settings.phoenix_project)
    return True


def evaluation_case_span(case_id: str, ticket_type: str):
    """Create a Phoenix parent span that links evaluation metrics to the ticket trace."""
    if _provider is None:
        from contextlib import nullcontext

        return nullcontext()
    return _provider.get_tracer("resolveai.evaluation").start_as_current_span(
        "evaluation.ticket",
        attributes={"resolveai.eval.case_id": case_id, "resolveai.eval.ticket_type": ticket_type},
    )


def shutdown_tracing() -> None:
    """Flush pending spans (call on shutdown, and at the end of CLI runs such as the evaluation)."""
    global _provider
    if _provider is not None:
        _provider.force_flush()
        _provider.shutdown()
        _provider = None
