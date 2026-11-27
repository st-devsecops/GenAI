"""`python -m resolveai setup` - build everything the agents read, idempotently.

1. system of record  - SQLite database with the deterministic Zyrovo seed data
2. customer models   - churn classifier + RFM tiers (your RES-101 story)
3. policy index      - ChromaDB + BM25 over knowledge/policies (needs the embedding model)
"""

from __future__ import annotations

import shutil

from rich.console import Console

from resolveai.config import get_settings
from resolveai.ml.models import MODEL_FILE, train
from resolveai.store.db import Store
from resolveai.store.seed import seed_database


def run_setup(console: Console, reset: bool = False, skip_index: bool = False, strict: bool = False) -> int:
    s = get_settings()
    if reset:
        for path in (s.db_path, s.checkpoint_db, s.trace_db):
            path.unlink(missing_ok=True)
        for folder in (s.chroma_dir, s.models_dir):  # the Chroma folder also holds the evidence memory
            shutil.rmtree(folder, ignore_errors=True)
        console.print("[dim]storage reset[/]")

    console.print(f"[bold]system of record[/]  {seed_database(Store(s.db_path), s.today)}")

    if (s.models_dir / MODEL_FILE).exists() and not reset:
        console.print("[bold]customer models[/]   already trained")
    else:
        try:
            console.print(f"[bold]customer models[/]   {train(s.models_dir)}")
        except NotImplementedError:
            console.print(
                "[bold]customer models[/]   [yellow]skipped - train() is story RES-101; run setup again when it is done[/]"
            )

    if skip_index:
        console.print("[bold]policy index[/]      skipped (--skip-index)")
    else:
        from resolveai.rag.retriever import PolicyRetriever

        try:
            console.print(f"[bold]policy index[/]      {PolicyRetriever.from_settings(s).index_policies()} chunks")
        except Exception as exc:  # embedding backend not up yet: orders and refunds still work
            console.print(
                f"[bold]policy index[/]      [red]failed[/] ({type(exc).__name__}: {str(exc)[:120]})\n"
                "                  Start Ollama (or set RESOLVE_EMBED_PROVIDER=fastembed) and run setup again."
            )
            return 2 if strict else 0
    console.print("[green]Setup complete.[/]")
    return 0
