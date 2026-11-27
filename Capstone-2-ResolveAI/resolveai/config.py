"""Central configuration. Every value can be overridden with an env var (prefix RESOLVE_)."""

from datetime import date
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RESOLVE_", env_file=".env", extra="ignore")

    # --- Storage ------------------------------------------------------------
    db_path: Path = Path("storage/zyrovo.sqlite")  # e-commerce system of record
    checkpoint_db: Path = Path("storage/checkpoints.sqlite")  # LangGraph conversation memory
    chroma_dir: Path = Path("storage/chroma")
    trace_db: Path = Path("storage/traces.sqlite")
    models_dir: Path = Path("storage/models")
    policies_dir: Path = Path("knowledge/policies")

    # "Today" for every date rule (return windows, delays). Fixed so evaluations are reproducible.
    today: date = date(2026, 10, 15)

    # --- LLMs (all free) ---------------------------------------------------------
    # small: triage, rewriting, composing replies   strong: tool-calling agents, complex cases
    small_provider: str = "ollama"
    small_model: str = "llama3.2"
    strong_provider: str = "ollama"
    strong_model: str = "llama3.1:8b"
    ollama_url: str = "http://localhost:11434"
    groq_api_key: str = ""
    # "ollama" (local, nomic-embed-text) or "fastembed" (ONNX on CPU - used on free cloud hosting with Groq)
    embed_provider: str = "ollama"
    embed_model: str = "nomic-embed-text"
    fastembed_model: str = "BAAI/bge-small-en-v1.5"
    temperature: float = 0.0
    llm_timeout_s: float = 300.0

    # --- Business rules ----------------------------------------------------------
    refund_auto_approve_limit: float = 5000.0  # rupees; above this a human must approve
    churn_risk_threshold: float = 0.6  # churn probability that triggers the retention crew
    retention_enabled: bool = True

    # --- Platform ------------------------------------------------------------------
    # Evidence memory: reuse graded policy evidence for near-identical questions (skips rewrite + grade)
    memory_enabled: bool = True
    memory_min_similarity: float = 0.95
    memory_ttl_s: int = 7 * 24 * 3600
    # Tracing: OTLP endpoint of an Arize Phoenix server, e.g. http://localhost:6006/v1/traces (empty = off)
    phoenix_endpoint: str = ""
    phoenix_project: str = "resolveai"
    max_agent_steps: int = 12  # safety net against runaway agent loops
    api_key: str = ""  # empty = auth disabled (local dev)


@lru_cache
def get_settings() -> Settings:
    return Settings()
