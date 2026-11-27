"""Preflight for an agent project: `python -m resolveai doctor`.

Besides "is the model server up", an agent system needs models that can CALL TOOLS, a seeded system of
record, trained customer models and an indexed policy base. Every check returns a Finding; the report is
one table, and the exit code is 1 when anything blocks you.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass

import httpx
from rich.console import Console
from rich.table import Table

from resolveai.config import Settings, get_settings

PASS, WARN, BLOCK = "pass", "warn", "block"
STYLE = {PASS: "[green]✔ pass[/]", WARN: "[yellow]! warn[/]", BLOCK: "[red]✘ block[/]"}
REQUIRED_PACKAGES = {
    "langgraph": "agents",
    "crewai": "retention crew",
    "mcp": "MCP server",
    "chromadb": "policy index",
    "sklearn": "customer models",
    "fastapi": "API",
    "gradio": "UI",
    "opentelemetry.sdk": "tracing",
    "openinference.instrumentation.langchain": "tracing",
    "pytest": "acceptance tests",
}


@dataclass
class Finding:
    area: str
    check: str
    status: str
    detail: str


def runtime_findings() -> list[Finding]:
    v = sys.version_info
    out = [
        Finding("Runtime", "Python", PASS, f"{v.major}.{v.minor}.{v.micro}")
        if (3, 11) <= (v.major, v.minor) < (3, 13)
        else Finding("Runtime", "Python", BLOCK, f"{v.major}.{v.minor} - use Python 3.11 or 3.12 and recreate .venv")
    ]
    missing = [
        f"{mod} ({why})"
        for mod, why in REQUIRED_PACKAGES.items()
        if importlib.util.find_spec(mod.split(".")[0]) is None or (("." in mod) and _missing_submodule(mod))
    ]
    out.append(
        Finding("Runtime", "Packages", BLOCK, "missing: " + ", ".join(missing) + " - pip install -r requirements-dev.txt")
        if missing
        else Finding("Runtime", "Packages", PASS, f"{len(REQUIRED_PACKAGES)} required packages importable")
    )
    return out


def _missing_submodule(mod: str) -> bool:
    try:
        return importlib.util.find_spec(mod) is None
    except ModuleNotFoundError:
        return True


def _ollama_models(s: Settings) -> tuple[list[str] | None, str]:
    try:
        return [m["name"] for m in httpx.get(f"{s.ollama_url}/api/tags", timeout=5).json().get("models", [])], ""
    except Exception as exc:
        return None, type(exc).__name__


def _pulled(model: str, names: list[str]) -> bool:
    return model in names or (":" not in model and f"{model}:latest" in names)


def _tool_capable(s: Settings, model: str) -> bool | None:
    """Ollama reports per-model capabilities; the ReAct order agent needs "tools". None = unknown (old Ollama)."""
    try:
        caps = httpx.post(f"{s.ollama_url}/api/show", json={"model": model}, timeout=10).json().get("capabilities")
    except Exception:
        return None
    return None if caps is None else "tools" in caps


def model_findings(s: Settings) -> list[Finding]:
    out: list[Finding] = []
    tiers = [("small tier", s.small_provider, s.small_model), ("strong tier", s.strong_provider, s.strong_model)]
    uses_ollama = any(p == "ollama" for _, p, _ in tiers) or s.embed_provider == "ollama"
    if uses_ollama:
        names, err = _ollama_models(s)
        if names is None:
            return [Finding("Models", "Ollama", BLOCK, f"not reachable at {s.ollama_url} ({err}) - start the Ollama app")]
        out.append(Finding("Models", "Ollama", PASS, f"{s.ollama_url}, {len(names)} models pulled"))
        for label, provider, model in tiers:
            if provider != "ollama":
                continue
            if not _pulled(model, names):
                out.append(Finding("Models", label, BLOCK, f"{model} not pulled - ollama pull {model}"))
                continue
            tools = _tool_capable(s, model)
            if tools is False:
                out.append(Finding("Models", label, BLOCK, f"{model} cannot call tools - pick llama3.1/llama3.2/qwen2.5"))
            else:
                out.append(Finding("Models", label, PASS, f"{model}" + (" (tool calling ✔)" if tools else "")))
        if s.embed_provider == "ollama":
            out.append(
                Finding("Models", "embeddings", PASS, s.embed_model)
                if _pulled(s.embed_model, names)
                else Finding("Models", "embeddings", BLOCK, f"{s.embed_model} not pulled - ollama pull {s.embed_model}")
            )
    if s.embed_provider == "fastembed":
        out.append(Finding("Models", "embeddings", PASS, f"fastembed {s.fastembed_model} (downloads once, CPU)"))
    groq = [m for _, p, m in tiers if p == "groq"]
    if groq:
        out.extend(groq_findings(s, groq))
    return out


def groq_findings(s: Settings, models: list[str]) -> list[Finding]:
    """The free /models endpoint validates the key and the model names without spending tokens."""
    if not s.groq_api_key:
        return [Finding("Models", "Groq key", BLOCK, "RESOLVE_GROQ_API_KEY is empty - free key at console.groq.com")]
    try:
        r = httpx.get("https://api.groq.com/openai/v1/models", headers={"Authorization": f"Bearer {s.groq_api_key}"}, timeout=15)
    except Exception as exc:
        return [Finding("Models", "Groq", WARN, f"api.groq.com unreachable ({type(exc).__name__}) - check your internet")]
    if r.status_code == 401:
        return [Finding("Models", "Groq key", BLOCK, "rejected (401) - paste a fresh key from console.groq.com")]
    if r.status_code != 200:
        return [Finding("Models", "Groq", WARN, f"HTTP {r.status_code} from Groq - try again later")]
    offered = {m["id"] for m in r.json().get("data", [])}
    out = [Finding("Models", "Groq key", PASS, "valid")]
    out += [
        Finding("Models", "Groq model", PASS, m)
        if m in offered
        else Finding("Models", "Groq model", BLOCK, f"{m} is no longer offered - see console.groq.com/docs/models")
        for m in dict.fromkeys(models)
    ]
    return out


def data_findings(s: Settings) -> list[Finding]:
    """Data is created by `python -m resolveai setup`; missing data is a warning, not a blocker, on day 1."""
    out = [
        Finding("Data", "System of record", PASS, str(s.db_path))
        if s.db_path.exists()
        else Finding("Data", "System of record", WARN, "not created yet - python -m resolveai setup"),
        Finding("Data", "Customer models", PASS, "trained")
        if (s.models_dir / "customer_models.joblib").exists()
        else Finding("Data", "Customer models", WARN, "not trained yet - finish RES-101, then python -m resolveai setup"),
    ]
    try:
        import chromadb

        names = []
        if s.chroma_dir.exists():
            names = [c.name for c in chromadb.PersistentClient(path=str(s.chroma_dir)).list_collections()]
    except Exception:
        names = []
    indexed = any(n.startswith("zyrovo_policies") and not n.endswith("_evidence") for n in names)
    out.append(
        Finding("Data", "Policy index", PASS, "indexed")
        if indexed
        else Finding("Data", "Policy index", WARN, "empty - python -m resolveai setup (needs the embedding model)")
    )
    return out


def machine_findings(s: Settings) -> list[Finding]:
    out: list[Finding] = []
    ram = None
    try:
        if platform.system() == "Darwin":
            ram = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])) / 1e9
        elif hasattr(os, "sysconf"):
            ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except Exception:
        pass
    if ram:
        out.append(
            Finding(
                "Machine",
                "RAM",
                PASS if ram >= 15 else WARN,
                f"{ram:.0f} GB" + ("" if ram >= 15 else " - consider Groq API for the strong model (check pricing)"),
            )
        )
    gpu = (
        "Apple Silicon"
        if platform.system() == "Darwin" and platform.machine() == "arm64"
        else ("NVIDIA" if shutil.which("nvidia-smi") else "")
    )
    local_llm = "ollama" in (s.small_provider, s.strong_provider)
    out.append(
        Finding("Machine", "Acceleration", PASS, gpu)
        if gpu
        else Finding(
            "Machine",
            "Acceleration",
            WARN if local_llm else PASS,
            "CPU only: 30-90 s/ticket; Groq API option (check pricing)" if local_llm else "not needed (Groq)",
        )
    )
    return out


def ship_findings(s: Settings) -> list[Finding]:
    """Sprint 3 tooling: warnings only - nobody needs Helm on day 1."""
    out = []
    for tool, why in (
        ("docker", "images + Compose"),
        ("minikube", "local cluster"),
        ("helm", "chart install"),
        ("kubectl", "cluster access"),
    ):
        out.append(
            Finding(
                "Sprint 3",
                tool,
                PASS if shutil.which(tool) else WARN,
                why if shutil.which(tool) else f"not installed yet ({why})",
            )
        )
    if s.phoenix_endpoint:
        try:
            httpx.get(s.phoenix_endpoint.split("/v1/")[0], timeout=3)
            out.append(Finding("Sprint 3", "Phoenix", PASS, s.phoenix_endpoint))
        except Exception:
            out.append(Finding("Sprint 3", "Phoenix", WARN, f"{s.phoenix_endpoint} unreachable - docker compose up phoenix"))
    return out


def run_doctor(console: Console) -> int:
    s = get_settings()
    with console.status("Checking your environment..."):
        findings = runtime_findings() + model_findings(s) + data_findings(s) + machine_findings(s) + ship_findings(s)
    table = Table(title="ResolveAI - doctor", title_justify="left")
    for col in ("Area", "Check", "Result", "Detail"):
        table.add_column(col)
    for f in findings:
        table.add_row(f.area, f.check, STYLE[f.status], f.detail)
    console.print(table)
    blockers = [f.check for f in findings if f.status == BLOCK]
    if blockers:
        console.print(f"\n[red bold]Fix before you start:[/] {', '.join(blockers)}\n")
        return 1
    console.print("\n[green bold]Ready.[/] Next: [bold]python -m resolveai board[/]\n")
    return 0
