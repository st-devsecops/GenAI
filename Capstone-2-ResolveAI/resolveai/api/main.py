"""ResolveAI REST API (FastAPI).

Run:  uvicorn resolveai.api.main:app --reload      Docs: http://localhost:8000/docs
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from resolveai.config import get_settings
from resolveai.llm import LLMUnavailable
from resolveai.observability.otel import setup_tracing, shutdown_tracing
from resolveai.service import ResolveService, ThreadOwnershipError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
log = logging.getLogger("resolveai.api")

_service: ResolveService | None = None


def get_service() -> ResolveService:
    global _service
    if _service is None:
        _service = ResolveService()
    return _service


def set_service(service: ResolveService | None) -> None:
    """Used by tests to inject a service with fake models."""
    global _service
    _service = service


@asynccontextmanager
async def lifespan(app: FastAPI):
    tracing = setup_tracing(get_settings())
    try:
        get_service()
        log.info("ResolveAI service ready (Phoenix tracing %s)", "on" if tracing else "off")
    except Exception as exc:  # keep the API up so /ready can report it
        log.error("Service init failed: %s", exc)
    yield
    shutdown_tracing()


app = FastAPI(
    title="ResolveAI",
    version="1.0.0",
    lifespan=lifespan,
    description="Autonomous multi-agent customer resolution for Zyrovo Retail (LangGraph + CrewAI). Free, open-source stack.",
)


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = get_settings().api_key
    if expected and x_api_key != expected:
        raise HTTPException(401, "Invalid or missing X-API-Key header")


@app.exception_handler(LLMUnavailable)
async def llm_unavailable(request: Request, exc: LLMUnavailable):
    # e.g. a missing Groq key on Hugging Face: say what to fix instead of a bare 500
    return JSONResponse(status_code=503, content={"detail": f"LLM backend not available: {exc}"})


@app.exception_handler(NotImplementedError)
async def not_implemented(request: Request, exc: NotImplementedError):
    return JSONResponse(
        status_code=501,
        content={
            "error": "not_implemented",
            "todo": str(exc),
            "hint": "Implement this story's TODO; check your sprint board with `python -m resolveai board`",
        },
    )


class ChatRequest(BaseModel):
    customer_id: str = Field(..., pattern=r"^CUST-\d{4}$", examples=["CUST-1002"])
    message: str = Field(..., min_length=1, max_length=2000, examples=["Where is my order ORD-50005?"])
    thread_id: str | None = Field(default=None, max_length=64, description="Omit to start a new conversation")


class DecisionRequest(BaseModel):
    approved: bool
    reviewer: str = Field(default="supervisor", min_length=1, max_length=60)


@app.get("/health", tags=["ops"])
def health():
    return {"status": "ok"}


@app.get("/ready", tags=["ops"])
def ready():
    try:
        svc = get_service()
        return {
            "status": "ready",
            "policy_chunks": svc.retriever.count(),
            "models": {t: getattr(m, "model", type(m).__name__) for t, m in svc.router.models.items()},
            "pending_approvals": len(svc.pending_approvals()),
            "evidence_memory": svc.memory.size() if svc.memory else None,
            "tracing": bool(get_settings().phoenix_endpoint),
        }
    except Exception as exc:
        return JSONResponse(status_code=503, content={"status": "not_ready", "error": str(exc)[:300]})


@app.get("/metrics", tags=["ops"], include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/v1/chat", tags=["conversation"], dependencies=[Depends(require_api_key)])
def chat(req: ChatRequest):
    try:
        return get_service().chat(req.customer_id, req.message, req.thread_id)
    except ThreadOwnershipError as exc:
        raise HTTPException(403, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/v1/threads/{thread_id}", tags=["conversation"], dependencies=[Depends(require_api_key)])
def thread(thread_id: str):
    history = get_service().history(thread_id)
    if not history:
        raise HTTPException(404, "Conversation not found")
    return {"thread_id": thread_id, "messages": history}


@app.get("/v1/threads/{thread_id}/trace", tags=["observability"], dependencies=[Depends(require_api_key)])
def trace(thread_id: str):
    return {"thread_id": thread_id, "nodes": get_service().traces(thread_id)}


@app.get("/v1/approvals", tags=["human-in-the-loop"], dependencies=[Depends(require_api_key)])
def approvals():
    return get_service().pending_approvals()


@app.post("/v1/approvals/{refund_id}", tags=["human-in-the-loop"], dependencies=[Depends(require_api_key)])
def decide(refund_id: str, req: DecisionRequest):
    try:
        return get_service().decide(refund_id, req.approved, req.reviewer)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
