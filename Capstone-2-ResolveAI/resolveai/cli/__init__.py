"""`python -m resolveai <command>` - the one command-line entry point for the whole project.

doctor     check your machine, models and data before you start
board      sprint board: which backlog stories pass their acceptance tests
setup      create the database, train the customer models, index the policies
eval       agent evaluation on the golden tickets (quality gate in CI)
serve      run the REST API (FastAPI)
ui         run the support-desk UI (Gradio)
mcp        run the MCP tool server (stdio)
"""

from __future__ import annotations

import functools
import sys

import typer
from rich.console import Console

for _stream in (sys.stdout, sys.stderr):  # Windows consoles/pipes may default to cp1252
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

console = Console()
app = typer.Typer(
    name="resolveai",
    help="ResolveAI - multi-agent customer resolution. Run a command with --help for its options.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)


def friendly(fn):
    """A command that reaches an unfinished TODO explains it instead of printing a traceback."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except NotImplementedError as exc:
            console.print(
                f"\n[bold yellow]This command needs a story you have not finished yet:[/] {exc}\n"
                "Implement it, then try again. Your sprint board: [bold]python -m resolveai board[/]"
            )
            raise typer.Exit(1) from None

    return wrapper


@app.command()
@friendly
def doctor() -> None:
    """Check Python, packages, the LLM backend, tool calling, data and Sprint 3 tooling."""
    from resolveai.cli.doctor import run_doctor

    raise typer.Exit(run_doctor(console))


@app.command()
def board(story: str = typer.Option("", help="Show the failing tests of one story, e.g. RES-203")) -> None:
    """Sprint board: each backlog story with the acceptance tests that prove it."""
    from resolveai.cli.board import run_board

    raise typer.Exit(run_board(console, story.upper()))


@app.command()
@friendly
def setup(
    reset: bool = typer.Option(False, help="Delete storage/ and rebuild everything"),
    skip_index: bool = typer.Option(False, help="Skip policy indexing (no embedding model needed)"),
    strict: bool = typer.Option(False, help="Exit non-zero if policy indexing fails (CI)"),
) -> None:
    """Create the Zyrovo database, train the customer models and index the policies (idempotent)."""
    from resolveai.cli.setup import run_setup

    raise typer.Exit(run_setup(console, reset=reset, skip_index=skip_index, strict=strict))


@app.command(
    "eval",
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
    add_help_option=False,
)
@friendly
def evaluate(ctx: typer.Context) -> None:
    """Agent evaluation on the golden tickets. All options go to the evaluator (try: eval --help)."""
    from evaluation.run_eval import main

    main(ctx.args)


@app.command()
def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    reload: bool = typer.Option(False, help="Restart on code changes (development)"),
) -> None:
    """Run the REST API. Docs at http://localhost:8000/docs"""
    import uvicorn

    uvicorn.run("resolveai.api.main:app", host=host, port=port, reload=reload, workers=1)


@app.command()
def ui(
    host: str = "127.0.0.1",
    port: int = 7860,
    api_url: str = typer.Option("", help="ResolveAI API URL (default: RESOLVE_API_URL or http://localhost:8000)"),
) -> None:
    """Run the Gradio support desk: customer chat, supervisor queue, agent traces."""
    import os
    import runpy
    from pathlib import Path

    if api_url:
        os.environ["RESOLVE_API_URL"] = api_url
    os.environ["GRADIO_SERVER_NAME"], os.environ["GRADIO_SERVER_PORT"] = host, str(port)
    runpy.run_path(str(Path.cwd() / "ui" / "gradio_app.py"), run_name="__main__")


@app.command()
def mcp() -> None:
    """Run the MCP tool server over stdio (for MCP clients such as the MCP Inspector or an IDE)."""
    from resolveai.mcp_server import mcp as server

    server.run(transport="stdio")


def run() -> None:
    app()
