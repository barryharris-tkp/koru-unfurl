"""Local web app: drop files in, get AI-ready outputs back.

`unfurl serve` starts it on 127.0.0.1 so nothing is reachable from the network
unless you choose otherwise. Jobs run one at a time (they share the GPU), and each
job keeps its uploads and outputs in its own folder under the data directory,
which the Delete button removes.
"""

from __future__ import annotations

import io
import json
import queue
import re
import shutil
import threading
import time
import traceback
import uuid
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from markdown_it import MarkdownIt
from rich.text import Text

from .config import Settings

ALLOWED = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".heic", ".heif", ".webp", ".bmp"}
MAX_FILE_MB = 200
STATIC = Path(__file__).parent / "static"

# What a user can ask for. "auto" picks from the page types found.
OUTPUTS = {
    "markdown": "Clean text (Markdown)",
    "chunks": "AI-ready chunks (JSONL)",
    "sops": "Procedure catalogue",
    "synthesis": "Workshop synthesis",
}
PROCEDURE_CUES = re.compile(
    r"\b(SOP[- ]?\w*|standard operating procedure|procedure|checklist|step\s*\d|responsib\w+|approv\w+)\b", re.I
)
HANDWRITTEN_KINDS = {"handwritten", "sticky_note", "sticky_board"}

_md = MarkdownIt("commonmark", {"html": False}).enable("table")


@dataclass
class Job:
    id: str
    created: float
    files: list[str]
    requested: list[str]  # ["auto"] or a subset of OUTPUTS
    status: str = "queued"  # queued | running | done | failed
    stage: str = "Waiting for the GPU"
    log: list[str] = field(default_factory=list)
    outputs: list[dict[str, str]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    pages: int = 0
    review: int = 0
    finished: float | None = None


class Jobs:
    def __init__(self, root: Path, cfg: Settings):
        self.root = root
        self.cfg = cfg
        self.root.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()
        self.queue: queue.Queue[str] = queue.Queue()
        self._load()
        threading.Thread(target=self._worker, daemon=True, name="unfurl-worker").start()

    # ---------- storage ----------
    def dir(self, job_id: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{12}", job_id):
            raise HTTPException(404, "no such job")
        return self.root / job_id

    def _load(self) -> None:
        for meta in self.root.glob("*/job.json"):
            try:
                job = Job(**json.loads(meta.read_text()))
            except (ValueError, TypeError):
                continue
            if job.status in ("queued", "running"):
                job.status, job.stage = "failed", "Interrupted: the app was stopped while this job ran"
            self.jobs[job.id] = job

    def save(self, job: Job) -> None:
        with self.lock:
            (self.dir(job.id) / "job.json").write_text(json.dumps(asdict(job)))

    def get(self, job_id: str) -> Job:
        self.dir(job_id)
        job = self.jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "no such job")
        return job

    # ---------- lifecycle ----------
    def submit(self, files: list[UploadFile], requested: list[str]) -> Job:
        job = Job(id=uuid.uuid4().hex[:12], created=time.time(), files=[], requested=requested)
        inbox = self.dir(job.id) / "in"
        inbox.mkdir(parents=True)
        for up in files:
            name = safe_name(up.filename or "upload")
            if Path(name).suffix.lower() not in ALLOWED:
                shutil.rmtree(self.dir(job.id))
                raise HTTPException(400, f"{name}: unsupported file type")
            target = _unique(inbox / name)
            size = 0
            with target.open("wb") as fh:
                while chunk := up.file.read(1 << 20):
                    size += len(chunk)
                    if size > MAX_FILE_MB << 20:
                        shutil.rmtree(self.dir(job.id))
                        raise HTTPException(413, f"{name} is over {MAX_FILE_MB} MB")
                    fh.write(chunk)
            job.files.append(target.name)
        if not job.files:
            shutil.rmtree(self.dir(job.id))
            raise HTTPException(400, "no files")
        self.jobs[job.id] = job
        self.save(job)
        self.queue.put(job.id)
        return job

    def delete(self, job_id: str) -> None:
        job = self.get(job_id)
        if job.status in ("queued", "running"):
            raise HTTPException(409, "the job is still running")
        shutil.rmtree(self.dir(job_id), ignore_errors=True)
        self.jobs.pop(job_id, None)

    def _worker(self) -> None:
        while True:
            job = self.jobs.get(self.queue.get())
            if job is None:
                continue
            try:
                self._run(job)
                job.status = "done"
                job.stage = "Done"
            except Exception as e:  # report, never kill the worker
                job.status = "failed"
                job.stage = f"Failed: {e}"
                job.log.append(traceback.format_exc(limit=3))
            job.finished = time.time()
            self.save(job)

    def _run(self, job: Job) -> None:
        from .pipeline import Pipeline

        base = self.dir(job.id)
        out = base / "out"
        out.mkdir(exist_ok=True)
        job.status = "running"

        def log(msg: Any) -> None:
            line = Text.from_markup(str(msg)).plain if isinstance(msg, str) else str(msg)
            job.log.append(line)
            del job.log[:-400]
            if line.startswith(("Granite", "Second reader", "Vision LLM")):
                job.stage = "Reading pages: " + line.split(":")[0]

        job.stage = "Looking at the pages"
        self.save(job)
        summary = Pipeline(self.cfg, out, log=log).run([base / "in"], {"engagement": job.id, "client": None, "tags": []})
        job.pages = int(summary.get("pages", 0))
        job.review = int(summary.get("pages_needing_review", 0))

        wanted = choose_outputs(out) if job.requested == ["auto"] else [o for o in job.requested if o in OUTPUTS]
        if job.requested == ["auto"]:
            job.notes.append("Picked automatically: " + ", ".join(OUTPUTS[o] for o in wanted))
        if "sops" in wanted:
            job.stage = "Building the procedure catalogue"
            self.save(job)
            try:
                from .sops import build

                build(out, self.cfg, job.id, log=log, label=job_label(job))
            except Exception as e:
                job.notes.append(f"Procedure catalogue skipped: {e}")
        if "synthesis" in wanted:
            job.stage = "Writing the workshop synthesis"
            self.save(job)
            try:
                from .synthesize import synthesize

                synthesize(out, self.cfg, job.id, label=job_label(job))
            except Exception as e:
                job.notes.append(f"Workshop synthesis skipped: {e}")
        job.outputs = list_outputs(out, job.id, wanted)


def job_label(job: Job) -> str:
    """A heading for a job's catalogue or synthesis: its files, not its id."""
    names = [Path(f).stem for f in job.files]
    return names[0] if len(names) == 1 else f"{names[0]} + {len(names) - 1} more"


def safe_name(name: str) -> str:
    name = Path(name.replace("\\", "/")).name
    name = re.sub(r"[^A-Za-z0-9._ -]+", "_", name).strip(" .") or "upload"
    return name[:120]


def _unique(path: Path) -> Path:
    n, stem = 1, path.stem
    while path.exists():
        path = path.with_name(f"{stem}-{n}{path.suffix}")
        n += 1
    return path


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def choose_outputs(out: Path) -> list[str]:
    """Text and chunks always; a synthesis when there are notes; a procedure
    catalogue when a multi-page document reads like a how-to binder."""
    wanted = ["markdown", "chunks"]
    chunks = _read_jsonl(out / "chunks.jsonl")
    if any(c.get("kind") in HANDWRITTEN_KINDS for c in chunks):
        wanted.append("synthesis")
    by_doc: dict[str, list[dict[str, Any]]] = {}
    for c in chunks:
        if c.get("kind") in ("printed", "mixed"):
            by_doc.setdefault(c.get("document", ""), []).append(c)
    for parts in by_doc.values():
        pages = {c.get("page") for c in parts}
        cues = len(PROCEDURE_CUES.findall(" ".join(str(c.get("text", "")) for c in parts)))
        if len(pages) >= 2 and cues >= 3:
            wanted.append("sops")
            break
    return wanted


def list_outputs(out: Path, job_id: str, wanted: list[str]) -> list[dict[str, str]]:
    found: list[dict[str, str]] = []

    def add(kind: str, label: str, path: Path) -> None:
        if path.exists():
            found.append({"kind": kind, "label": label, "path": path.relative_to(out).as_posix()})

    if "markdown" in wanted:
        for doc in sorted((out / "docs").glob("*/document.md")):
            add("markdown", doc.parent.name.rsplit("-", 1)[0], doc)
    if "chunks" in wanted:
        add("chunks", "chunks.jsonl", out / "chunks.jsonl")
    if "sops" in wanted:
        add("sops", "sops.md", out / "sops.md")
    if "synthesis" in wanted:
        add("synthesis", f"synthesis-{job_id}.md", out / f"synthesis-{job_id}.md")
    if _read_jsonl(out / "index.jsonl") and any(d.get("pages_needing_review") for d in _read_jsonl(out / "index.jsonl")):
        add("review", "review.md", out / "review.md")
    return found


def create_app(cfg: Settings | None = None, data_dir: Path | None = None) -> FastAPI:
    cfg = cfg or Settings.load(None)
    jobs = Jobs(data_dir or Path.home() / ".local/share/koru-unfurl/jobs", cfg)
    app = FastAPI(title="Koru Unfurl", docs_url=None, redoc_url=None)
    app.state.jobs = jobs
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    def out_file(job_id: str, rel: str) -> Path:
        out = (jobs.dir(job_id) / "out").resolve()
        path = (out / rel).resolve()
        if not path.is_relative_to(out) or not path.is_file():
            raise HTTPException(404, "no such file")
        return path

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC / "index.html").read_text()

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        from .handwriting import VisionLLM

        try:
            import torch

            gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        except ImportError:
            gpu = None
        problem = VisionLLM(cfg).check()
        return {"gpu": gpu, "vision_model": cfg.vision_model, "vision_problem": problem}

    @app.get("/api/outputs")
    def outputs() -> dict[str, str]:
        return OUTPUTS

    @app.get("/api/jobs")
    def list_jobs() -> list[dict[str, Any]]:
        rows = sorted(jobs.jobs.values(), key=lambda j: j.created, reverse=True)
        return [{"id": j.id, "created": j.created, "files": j.files, "status": j.status, "pages": j.pages} for j in rows[:50]]

    @app.post("/api/jobs")
    def create(files: list[UploadFile] = File(...), outputs: str = Form("auto")) -> dict[str, str]:
        requested = [o for o in outputs.split(",") if o in OUTPUTS] or ["auto"]
        return {"id": jobs.submit(files, requested).id}

    @app.get("/api/jobs/{job_id}")
    def status(job_id: str) -> dict[str, Any]:
        job = jobs.get(job_id)
        ahead = list(jobs.queue.queue).index(job_id) if job_id in jobs.queue.queue else None
        return asdict(job) | {"log": job.log[-60:], "queue_position": ahead}

    @app.get("/api/jobs/{job_id}/view/{rel:path}", response_class=HTMLResponse)
    def view(job_id: str, rel: str) -> str:
        path = out_file(job_id, rel)
        if path.suffix == ".md":
            return _md.render(re.sub(r"<!--.*?-->", "", path.read_text(), flags=re.S))
        if path.suffix in (".jsonl", ".json"):
            lines = path.read_text().splitlines()
            shown = "\n".join(lines[:40]) + (f"\n… {len(lines) - 40} more lines" if len(lines) > 40 else "")
            return "<pre>" + shown.replace("&", "&amp;").replace("<", "&lt;") + "</pre>"
        raise HTTPException(415, "no preview for this file type")

    @app.get("/api/jobs/{job_id}/file/{rel:path}")
    def download(job_id: str, rel: str) -> FileResponse:
        path = out_file(job_id, rel)
        return FileResponse(path, filename=path.name)

    @app.get("/api/jobs/{job_id}/zip")
    def zip_all(job_id: str) -> StreamingResponse:
        jobs.get(job_id)
        out = jobs.dir(job_id) / "out"
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(out.rglob("*")):
                if p.is_file():
                    zf.write(p, p.relative_to(out).as_posix())
        buf.seek(0)
        headers = {"Content-Disposition": f'attachment; filename="unfurl-{job_id}.zip"'}
        return StreamingResponse(buf, media_type="application/zip", headers=headers)

    @app.delete("/api/jobs/{job_id}")
    def remove(job_id: str) -> dict[str, bool]:
        jobs.delete(job_id)
        return {"deleted": True}

    return app
