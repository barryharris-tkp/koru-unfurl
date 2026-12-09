"""Command line: unfurl serve | run | synthesize | sops | doctor."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from .classify import Kind
from .config import Settings

app = typer.Typer(add_completion=False, help="Scan pipeline for notes, sticky walls and scanned documents.")
console = Console()


@app.command()
def run(
    inputs: list[Path] = typer.Argument(..., exists=True, help="Files or folders (images, PDFs)"),
    out: Path = typer.Option(Path("out"), "--out", "-o", help="Output folder"),
    engagement: Optional[str] = typer.Option(None, "--engagement", "-e", help="Engagement id, e.g. ACME-2026-Q4"),
    client: Optional[str] = typer.Option(None, "--client"),
    tag: list[str] = typer.Option([], "--tag", "-t", help="Tag(s) stored on every chunk"),
    kind: Optional[Kind] = typer.Option(None, "--kind", help="Skip detection and force a route"),
    critical: list[str] = typer.Option([], "--critical", help="Glob(s) of files that go straight to the 2B model"),
    force: bool = typer.Option(False, "--force", help="Reprocess files already done"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="unfurl.yaml"),
):
    """Transcribe inputs into markdown/JSON, RAG chunks and a review queue."""
    from .pipeline import Pipeline

    cfg = Settings.load(config)
    cfg.critical_globs = [*cfg.critical_globs, *critical]
    out.mkdir(parents=True, exist_ok=True)
    meta = {"engagement": engagement, "client": client, "tags": tag}
    summary = Pipeline(cfg, out, log=console.print).run(inputs, meta, force=force, force_kind=kind)
    console.print_json(json.dumps(summary))
    console.print(f"Chunks: {out / 'chunks.jsonl'}   Review: {out / 'review.md'}")


@app.command()
def synthesize(
    out: Path = typer.Option(Path("out"), "--out", "-o", help="Output folder of a previous run"),
    engagement: Optional[str] = typer.Option(None, "--engagement", "-e", help="Only this engagement's items"),
    include_printed: bool = typer.Option(False, "--include-printed", help="Also use typed/printed pages"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
):
    """Cluster sticky notes and handwritten notes into themes, actions and questions."""
    from .synthesize import synthesize as run_synthesis

    path = run_synthesis(out, Settings.load(config), engagement, include_printed)
    console.print(f"Wrote {path}")


@app.command()
def sops(
    out: Path = typer.Option(Path("out"), "--out", "-o", help="Output folder of a previous run"),
    engagement: Optional[str] = typer.Option(None, "--engagement", "-e", help="Only this engagement's documents"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
):
    """Split scanned binders into procedures and build a procedure catalogue (sops.md)."""
    from .sops import build

    path = build(out, Settings.load(config), engagement, log=console.print)
    console.print(f"Wrote {path}")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Use 0.0.0.0 only on a network you trust: there is no login"),
    port: int = typer.Option(8484),
    data: Path = typer.Option(Path.home() / ".local/share/koru-unfurl/jobs", help="Where uploads and results are kept"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
):
    """Start the web app: drop files in a browser, get outputs back."""
    import uvicorn

    from .web import create_app

    console.print(f"Koru Unfurl is running at [bold]http://{host}:{port}[/]  (Ctrl+C to stop)")
    uvicorn.run(create_app(Settings.load(config), data), host=host, port=port, log_level="warning")


@app.command()
def doctor(config: Optional[Path] = typer.Option(None, "--config", "-c")):
    """Check that Tesseract, the GPU, Granite weights and the Ollama model are ready."""
    from .handwriting import VisionLLM

    cfg = Settings.load(config)
    ok = True

    def line(good: bool, text: str) -> None:
        nonlocal ok
        ok &= good
        console.print(f"[{'green' if good else 'red'}]{'✓' if good else '✗'}[/] {text}")

    line(shutil.which("tesseract") is not None, "tesseract on PATH")
    try:
        import torch

        cuda = torch.cuda.is_available()
        line(cuda, f"CUDA GPU: {torch.cuda.get_device_name(0) if cuda else 'none (Granite will be slow on CPU)'}")
    except ImportError:
        line(False, "torch not installed")
    from huggingface_hub import try_to_load_from_cache

    for repo in ("ibm-granite/granite-docling-v2-500m", "ibm-granite/granite-docling-v2-2b"):
        cached = isinstance(try_to_load_from_cache(repo, "config.json"), str)
        line(cached, f"{repo} {'downloaded' if cached else 'not downloaded (hf download ' + repo + ')'}")
    problem = VisionLLM(cfg).check()
    line(problem is None, problem or f"Ollama vision model {cfg.vision_model}")
    raise typer.Exit(0 if ok else 1)
