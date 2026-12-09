"""The run: ingest -> clean up -> classify -> route -> verify/escalate -> write.

Work happens in passes so that only one model holds the GPU at a time:
(1) clean up and classify every page, (2) Granite Docling on printed pages,
(3) a small OCR model gives a second reading of handwriting and notes,
(4) the local vision LLM transcribes handwriting and notes, and pages where
its reading disagrees with the second reading go to review.

Nothing in passes 2-3 is allowed to abort the run: a failure on one page is
recorded on that page and sends it to the review queue.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from . import outputs
from .classify import Kind, PageSignals, classify
from .config import PIPELINE_VERSION, Settings
from .granite import Granite, GraniteResult
from .handwriting import VisionLLM, VisionResult
from .ingest import discover, load_pages, sha256
from .preprocess import StickyNote, crop_note, mark_notes, prepare
from .second_reader import Reading, SecondReader, disagreement
from .verify import verify_granite

Log = Callable[[str], None]


@dataclass
class Page:
    doc_dir: Path
    page_no: int
    image_path: Path
    signals: PageSignals
    steps: list[str]
    stickies: list[StickyNote]
    critical: bool
    ink_ratio: float = 0.0
    sharpness: float = 0.0
    attempts: list[dict[str, Any]] = field(default_factory=list)
    markdown: str = ""
    engine: str = ""
    confidence: float | None = None
    review: list[str] = field(default_factory=list)
    notes: list[dict[str, Any]] = field(default_factory=list)
    granite_doc: dict[str, Any] | None = None
    headings: list[str] = field(default_factory=list)
    vision_fallback: bool = False  # printed page Granite couldn't read
    second: Reading | None = None  # whole-page second reading
    second_notes: dict[int, Reading] = field(default_factory=dict)  # per sticky note

    def record(self) -> dict[str, Any]:
        s = self.signals
        return {
            "page": self.page_no,
            "image": self.image_path.name,
            "kind": s.kind.value,
            "classify_reason": s.reason,
            "ocr": {"words": s.words, "confident": s.strong_words, "ratio": s.strong_ratio},
            "preprocess": self.steps,
            "sharpness": self.sharpness,
            "critical": self.critical,
            "vision_fallback": self.vision_fallback,
            "attempts": self.attempts,
            "second_reading": self.second.text if self.second else None,
            "engine": self.engine,
            "confidence": self.confidence,
            "needs_review": bool(self.review),
            "review_reasons": self.review,
            "board_headings": self.headings,
            "notes": self.notes,
            "markdown": self.markdown,
        }


@dataclass
class Doc:
    src: Path
    dir: Path
    digest: str
    pages: list[Page]
    error: str | None = None


def slugify(path: Path, digest: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "-", path.stem).strip("-.")[:60] or "doc"
    return f"{stem}-{digest[:8]}"


def _granite_attempt(res: GraniteResult, ok: bool, reasons: list[str], coverage) -> dict[str, Any]:
    return {
        "engine": res.preset,
        "ok": ok,
        "reasons": reasons,
        "ocr_coverage": coverage,
        "stop_reason": res.stop_reason,
        "seconds": res.seconds,
    }


def _vision_attempt(task: str, res: VisionResult) -> dict[str, Any]:
    return {
        "engine": f"ollama:{res.model}",
        "task": task,
        "confidence": res.confidence,
        "uncertain_marks": res.uncertain_marks,
        "seconds": res.seconds,
        "errors": res.errors,
    }


def _short_error(e: BaseException) -> str:
    return f"{type(e).__name__}: {e}"[:300]


class Pipeline:
    def __init__(self, cfg: Settings, out_dir: Path, log: Log = print):
        self.cfg = cfg
        self.out = out_dir
        self.log = log
        self.granite = {p: Granite(p, cfg) for p in {cfg.default_preset, cfg.escalation_preset}}
        self.vision = VisionLLM(cfg)
        self.second = SecondReader(cfg)

    # ---------- pass 1: ingest, clean up, classify ----------
    def _prepare_doc(self, src: Path, digest: str, force_kind: Kind | None) -> Doc:
        doc_dir = self.out / "docs" / slugify(src, digest)
        (doc_dir / "pages").mkdir(parents=True, exist_ok=True)
        critical = any(fnmatch.fnmatch(src.name, g) for g in self.cfg.critical_globs)
        doc = Doc(src, doc_dir, digest, [])
        try:
            for sp in load_pages(src, self.cfg.render_dpi, self.cfg.max_image_side):
                prep = prepare(sp.image)
                signals = classify(prep, self.cfg)
                if force_kind is not None:
                    signals.reason = f"forced (detector said {signals.kind.value}: {signals.reason})"
                    signals.kind = force_kind
                img_path = doc_dir / "pages" / f"page-{sp.page_no:03d}.png"
                prep.image.save(img_path)
                page = Page(doc_dir, sp.page_no, img_path, signals, prep.steps, prep.stickies, critical, prep.ink_ratio, prep.sharpness)
                if signals.kind != Kind.BLANK and prep.sharpness < self.cfg.min_sharpness:
                    page.review.append(f"photo looks blurry (sharpness {prep.sharpness:.0f}): retake it if anything is misread")
                doc.pages.append(page)
                self.log(f"  p{sp.page_no}: {signals.kind.value} ({signals.reason}){' ' + ', '.join(prep.steps) if prep.steps else ''}")
        except Exception as e:  # corrupt PDF/image, unreadable file
            doc.error = f"could not read file: {_short_error(e)}"
            self.log(f"  [red]{doc.error}[/]")
        if not doc.pages and not doc.error:
            doc.error = "file has no pages"
        return doc

    # ---------- pass 2: Granite Docling with verify/escalate ----------
    def _run_granite(self, page: Page) -> bool:
        """True if some Granite model's output passed the checks."""
        presets = [self.cfg.escalation_preset] if page.critical else [self.cfg.default_preset, self.cfg.escalation_preset]
        presets = list(dict.fromkeys(presets))  # default and escalation may be the same model
        best: tuple[GraniteResult, tuple[bool, float], list[str]] | None = None
        for preset in presets:
            try:
                res = self.granite[preset].convert(page.image_path)
            except Exception as e:
                page.attempts.append({"engine": preset, "ok": False, "reasons": [_short_error(e)]})
                self.log(f"  p{page.page_no}: {preset} ERROR {_short_error(e)}")
                continue
            verdict = verify_granite(res, page.signals.ocr_vocab, page.signals.words, self.cfg)
            page.attempts.append(_granite_attempt(res, verdict.ok, verdict.reasons, verdict.coverage))
            self.log(f"  p{page.page_no}: {preset} {'ok' if verdict.ok else 'FAILED: ' + '; '.join(verdict.reasons)} ({res.seconds}s)")
            score = (verdict.ok, verdict.coverage or 0.0)
            if best is None or score > best[1]:
                best = (res, score, verdict.reasons)
            if verdict.ok:
                break
        if best is None:
            page.review.append("Granite failed to run on every model")
            return False
        res, (ok, _), reasons = best
        page.markdown, page.engine, page.granite_doc = res.markdown, res.preset, res.document
        if not ok:
            page.review.append(f"Granite output failed checks on every model (kept {res.preset}): " + "; ".join(reasons))
        return ok

    # ---------- pass 3: second reading of handwriting ----------
    def _run_second(self, page: Page) -> None:
        img = Image.open(page.image_path).convert("RGB")
        if page.signals.kind == Kind.STICKY_BOARD:
            for i, note in enumerate(page.stickies, 1):
                page.second_notes[i] = self.second.read(crop_note(img, note))
            readings = list(page.second_notes.values())
        else:
            page.second = self.second.read(img)
            readings = [page.second]
        errors = sorted({r.error for r in readings if r.error})
        page.attempts.append({
            "engine": self.second.repo,
            "task": "second reading",
            "seconds": round(sum(r.seconds for r in readings), 2),
            "errors": errors,
        })

    def _compare(self, page: Page, text: str, reading: Reading | None, label: str = "") -> float | None:
        """Flag the page when the two readers disagree; returns the disagreement."""
        if reading is None or reading.error:
            return None
        d = round(disagreement(text, reading.text), 3)
        if d > self.cfg.max_disagreement:
            where = f"{label}: " if label else ""
            page.review.append(f"{where}the two readers disagree on {d:.0%} of the text: check against the image")
        return d

    # ---------- pass 4: local vision LLM ----------
    def _run_vision(self, page: Page) -> None:
        kind = page.signals.kind
        img = Image.open(page.image_path).convert("RGB")
        if kind == Kind.STICKY_BOARD:
            self._run_board(page, img)
            return
        if kind == Kind.MIXED:
            res = self.vision.annotations(img)
            page.attempts.append(_vision_attempt("annotations", res))
            items = [a for a in res.data.get("annotations", []) if isinstance(a, dict)]
            if items:
                lines = [f"- **{str(a.get('near', '')).strip() or '(margin)'}**: {str(a.get('text', '')).strip()}" for a in items]
                page.markdown = (page.markdown + "\n\n### Handwritten entries\n\n" + "\n".join(lines)).strip()
            page.engine = f"{page.engine}+ollama"
            page.confidence = res.confidence
            self._flag_vision(page, res)
            return
        # Handwritten page, single sticky note, or a printed page Granite failed on.
        res = self.vision.note(img) if kind == Kind.STICKY_NOTE else self.vision.page(img)
        page.attempts.append(_vision_attempt("fallback page" if page.vision_fallback else kind.value, res))
        text = str(res.data.get("markdown") or res.data.get("text") or "").strip()
        if page.vision_fallback and (not text or res.errors):
            page.review.append("vision fallback produced nothing usable; kept Granite's output")
            return
        page.markdown = text
        page.engine = f"ollama:{res.model}"
        page.confidence = res.confidence
        self._flag_vision(page, res)
        d = self._compare(page, text, page.second)
        if d is not None:
            page.attempts[-1]["disagreement"] = d
        if not text and (page.signals.words >= 3 or page.ink_ratio > 0.01):
            page.review.append("empty transcription, but the page has writing on it")

    def _flag_vision(self, page: Page, res: VisionResult, label: str = "") -> None:
        where = f"{label}: " if label else ""
        if res.errors:
            page.review.append(f"{where}{'; '.join(res.errors)}")
        if res.confidence < self.cfg.review_confidence:
            page.review.append(f"{where}model confidence {res.confidence:.2f}")
        if res.uncertain_marks:
            page.review.append(f"{where}{res.uncertain_marks} illegible/uncertain word(s)")

    def _run_board(self, page: Page, img: Image.Image) -> None:
        layout = self.vision.board_labels(mark_notes(img, page.stickies))
        page.attempts.append(_vision_attempt("board_layout", layout))
        if layout.errors:
            page.review.append(f"board headings: {'; '.join(layout.errors)} (notes grouped by position only)")
        headings: dict[int, str] = {}
        for p_ in layout.data.get("placements", []):
            try:
                headings[int(p_["note"])] = str(p_.get("heading", ""))
            except (KeyError, TypeError, ValueError):
                continue
        notes = []
        for i, note in enumerate(page.stickies, 1):
            res = self.vision.note(crop_note(img, note))
            page.attempts.append(_vision_attempt(f"note {i}", res))
            text = str(res.data.get("text") or "").strip()
            second_text = page.second_notes[i].text if i in page.second_notes else ""
            confident_blank = not text and not second_text and not res.errors and res.confidence >= self.cfg.review_confidence
            if confident_blank:
                continue  # a genuinely empty note
            if not text:
                text = "[could not read this note]"
            x, y, w, h = note.box
            second = page.second_notes.get(i)
            flagged = len(page.review)
            d = None if text.startswith("[could not") else self._compare(page, text, second, f"note {i}")
            needs = bool(res.errors) or res.confidence < self.cfg.review_confidence or res.uncertain_marks > 0 or text.startswith("[could not") or len(page.review) > flagged
            notes.append({"id": i, "text": text, "color": note.color, "box": [x, y, w, h], "confidence": res.confidence,
                          "needs_review": needs, "disagreement": d,
                          "second_reading": second.text if second and not second.error else None})
            if needs:
                self._flag_vision(page, res, f"note {i}")
                if text.startswith("[could not"):
                    page.review.append(f"note {i}: could not be read")
        outputs.group_notes(notes, headings)
        page.headings = [str(h) for h in layout.data.get("headings", []) if isinstance(h, (str, int, float))]
        page.notes = notes
        page.markdown = outputs.board_markdown(notes)
        page.engine = f"ollama:{self.cfg.vision_model}"
        page.confidence = round(min((n["confidence"] for n in notes), default=0.0), 3)
        if not notes:
            page.review.append("no readable notes found on the board")

    # ---------- the run ----------
    def _skip_key(self, meta: dict[str, Any], force_kind: Kind | None) -> dict[str, Any]:
        return {"pipeline_version": PIPELINE_VERSION, "settings": asdict(self.cfg), "meta": meta, "force_kind": force_kind}

    def _write(self, doc: Doc, meta: dict[str, Any], key: dict[str, Any]) -> None:
        manifest = {
            "source": str(doc.src),
            # Identifies the source file across runs without storing its absolute path.
            "source_key": hashlib.sha256(str(doc.src.resolve()).encode()).hexdigest()[:16],
            "file_name": doc.src.name,
            "sha256": doc.digest,
            "processed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "pipeline_version": PIPELINE_VERSION,
            "settings": asdict(self.cfg),
            "skip_key": key,
            **meta,
            "error": doc.error,
            "pages": [p.record() for p in doc.pages],
        }
        outputs.write_document(doc.dir, manifest, {p.page_no: p.granite_doc for p in doc.pages if p.granite_doc})

    def run(self, inputs: list[Path], meta: dict[str, Any], force: bool = False, force_kind: Kind | None = None) -> dict[str, Any]:
        files = discover(inputs, exclude=self.out)
        self.log(f"{len(files)} file(s) found")
        key = json.loads(json.dumps(self._skip_key(meta, force_kind)))
        docs: list[Doc] = []
        skipped = 0
        for src in files:
            digest = sha256(src)
            manifest = self.out / "docs" / slugify(src, digest) / "manifest.json"
            if not force and manifest.exists():
                old = json.loads(manifest.read_text())
                if old.get("skip_key") == key and not old.get("error"):
                    skipped += 1
                    self.log(f"skip {src.name} (already processed with these options; --force to redo)")
                    continue
            self.log(f"{src.name}")
            doc = self._prepare_doc(src, digest, force_kind)
            docs.append(doc)
            self._write(doc, meta, key)  # pass-1 state is on disk even if a later pass dies

        all_pages = [p for d in docs for p in d.pages]
        granite_pages = [p for p in all_pages if p.signals.kind in (Kind.PRINTED, Kind.MIXED)]
        if granite_pages:
            if self.vision.loaded():
                self.log("unloading the vision LLM from the GPU to make room for Granite")
                self.vision.unload()
            self.log(f"Granite Docling: {len(granite_pages)} page(s)")
            granite_ok = {id(p): self._run_granite(p) for p in granite_pages}
            # A "printed" page Granite couldn't read is often neat block-capital
            # handwriting: let the vision LLM try too. It stays on the review
            # queue either way, and stays kind=printed.
            for p in granite_pages:
                if p.signals.kind == Kind.PRINTED and not granite_ok[id(p)]:
                    p.vision_fallback = True
                    p.review.append("printed page re-read by the vision LLM: check against the image")
            for d in docs:
                self._write(d, meta, key)

        for g in self.granite.values():
            g.close()

        second_pages = [p for p in all_pages if p.signals.kind in (Kind.HANDWRITTEN, Kind.STICKY_NOTE, Kind.STICKY_BOARD)]
        if second_pages and self.second.enabled:
            if self.vision.loaded():
                self.vision.unload()
            self.log(f"Second reader ({self.second.repo}): {len(second_pages)} page(s)")
            for p in second_pages:
                self._run_second(p)
                if p.attempts[-1]["errors"]:
                    self.log(f"  [yellow]p{p.page_no}: second reader failed: {p.attempts[-1]['errors'][0]}[/]")
            self.second.close()

        vision_pages = [p for p in all_pages if p.vision_fallback or p.signals.kind not in (Kind.PRINTED, Kind.BLANK)]
        if vision_pages:
            problem = self.vision.check()
            if problem:
                self.log(f"[red]vision LLM unavailable: {problem}[/]")
                for p in vision_pages:
                    p.review.append(f"not transcribed: {problem}")
            else:
                self.log(f"Vision LLM: {len(vision_pages)} page(s)")
                for p in vision_pages:
                    try:
                        self._run_vision(p)
                    except Exception as e:
                        p.review.append(f"vision step crashed: {_short_error(e)}")
                        self.log(traceback.format_exc(limit=2))
                    self.log(f"  {p.doc_dir.name} p{p.page_no}: {p.engine} conf={p.confidence} {'REVIEW' if p.review else 'ok'}")

        for p in all_pages:
            if p.signals.kind == Kind.BLANK:
                p.engine = "none"
                if p.ink_ratio > 0.001:
                    p.review.append(f"treated as blank, but has faint marks (ink {p.ink_ratio:.2%})")
            if p.signals.kind == Kind.PRINTED and not p.review:
                p.confidence = None  # Granite gives no calibrated score; the checks passed

        for d in docs:
            self._write(d, meta, key)

        summary = outputs.rebuild_indexes(self.out)
        summary["processed"] = len(docs)
        summary["skipped"] = skipped
        summary["failed_files"] = [d.src.name for d in docs if d.error]
        return summary
